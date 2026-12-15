//! `StudioState` undo/redo history and CST patch application.

use std::collections::BTreeMap;
use std::sync::Arc;

use calibr::model::{
    CstPatch, Expr, FeatureDag, FeatureId, ModelError, ModelStore, ParameterTable, PatchOp,
    is_valid_param_name,
};

use super::{InspectorPanel, StudioState};
use crate::document::{CommandHistory, open_session_model_store_guarded};
use crate::error::AppError;

impl StudioState {
    /// Ensures `self.history.doc` reflects `self.params` when starting from a showcase scene.
    pub(crate) fn ensure_history_seeded(&mut self) {
        if !self.params.is_empty() && self.history.undo_stack.undo_len() == 0 && !self.history.dirty
        {
            let doc_params = self.history.extract_param_rows();
            if doc_params
                .iter()
                .all(|dp| self.params.iter().all(|sp| sp.name != dp.name))
            {
                self.history = CommandHistory::from_params(&self.params);
            }
        }
    }

    /// Attaches an explicit [`ModelStore`] checkpoint cache used by `evaluate_document_with_store`.
    pub fn set_cache_store(&mut self, store: Arc<ModelStore>) {
        self.cache_store = Some(store);
    }

    pub(super) fn ensure_cache_store(&mut self) -> Option<Arc<ModelStore>> {
        if self.cache_store.is_none()
            && let Some((store, guard)) = open_session_model_store_guarded()
        {
            self.cache_store = Some(store);
            self.cache_store_guard = Some(guard);
        }
        self.cache_store.as_ref().map(Arc::clone)
    }

    /// Returns the next feature identifier after the active rollback cursor, if any, so new
    /// features insert at the rollback frontier instead of after rolled-back tail features.
    #[must_use]
    pub(crate) fn insert_before_feature(&self) -> Option<FeatureId> {
        let features = self.history.doc.features();
        if let Some(rollback_fid) = self.history.doc.header().rollback
            && let Some(pos) = features.iter().position(|f| f.id == rollback_fid)
        {
            return features.get(pos + 1).map(|f| f.id);
        }
        self.rollback_index
            .and_then(|idx| features.get(idx + 1).map(|f| f.id))
    }

    /// Applies a real `CstPatch` to `self.history.doc`, syncs UI parameters, and triggers live regen
    /// through `evaluate_document_with_store` when features are present.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the patch or live parametric evaluation fails.
    pub fn apply_cst_patch(
        &mut self,
        mut patch: CstPatch,
        label: impl Into<String>,
    ) -> Result<(), AppError> {
        self.ensure_history_seeded();
        let has_rollback =
            self.rollback_index.is_some() || self.history.doc.header().rollback.is_some();
        let has_explicit_cursor = patch
            .ops
            .iter()
            .any(|op| matches!(op, PatchOp::SetRollbackCursor(_)));
        if has_rollback && !has_explicit_cursor {
            let last_inserted = patch.ops.iter().rev().find_map(|op| match op {
                PatchOp::InsertFeature { feature, .. } => Some(feature.id),
                _ => None,
            });
            if let Some(fid) = last_inserted {
                patch.ops.push(PatchOp::SetRollbackCursor(Some(fid)));
            }
        }
        let had_ops = !patch.is_empty();
        self.history.apply_patch(patch, label)?;
        if had_ops {
            self.copilot.preview_ghost_bodies.clear();
            if let Some(pending) = self.copilot.pending_patch.as_mut() {
                pending.revision_conflict = true;
            }
        }
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        } else {
            if had_ops {
                self.scene.scalar_legend = None;
            }
            self.bump_geometry_revision();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        Ok(())
    }

    /// Applies an editable parameter expression update via [`CommandHistory`](crate::document::CommandHistory) and triggers live regen.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if the parameter name or expression is invalid.
    pub fn apply_param_edit(&mut self, name: &str, expr: &str) -> Result<(), AppError> {
        let trimmed_name = name.trim();
        let trimmed_expr = expr.trim();
        if trimmed_name.is_empty() || trimmed_expr.is_empty() {
            return Err(AppError::Cli(
                "parameter name and expression must be non-empty".to_string(),
            ));
        }
        self.ensure_history_seeded();
        let (resolved_expr, patch) = crate::document::upsert_param_patch_with_unit(
            &self.history.doc,
            trimmed_name,
            trimmed_expr,
        )?;
        self.apply_cst_patch(patch, format!("Set {trimmed_name} = {resolved_expr}"))?;

        if let InspectorPanel::FeatureEdit { ref mut fields, .. } = self.inspector {
            for (k, v) in fields.iter_mut() {
                if k == trimmed_name {
                    *v = resolved_expr.clone();
                }
            }
        }
        self.toast = Some((false, format!("Updated {trimmed_name} = {resolved_expr}")));
        Ok(())
    }

    /// Adds a new named model parameter via `PatchOp::UpsertParam` with full undo/redo.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the name is invalid, already exists, or expression evaluation fails.
    pub fn add_param(&mut self, name: &str, expr: &str) -> Result<(), AppError> {
        let trimmed_name = name.trim();
        let trimmed_expr = expr.trim();
        if trimmed_name.is_empty() || trimmed_expr.is_empty() {
            return Err(AppError::Cli(
                "parameter name and expression must be non-empty".to_string(),
            ));
        }
        if !is_valid_param_name(trimmed_name) {
            return Err(AppError::Cli(format!(
                "invalid parameter name '{trimmed_name}'"
            )));
        }
        self.ensure_history_seeded();
        if self
            .history
            .doc
            .params()
            .iter()
            .any(|p| p.name == trimmed_name)
        {
            return Err(AppError::Cli(format!(
                "parameter '{trimmed_name}' already exists"
            )));
        }
        let mut raw_map = BTreeMap::new();
        for p in self.history.doc.params() {
            raw_map.insert(p.name.clone(), p.expr.clone());
        }
        raw_map.insert(trimmed_name.to_string(), trimmed_expr.to_string());
        let _ = ParameterTable::from_exprs_with_unit(&raw_map, self.history.doc.header().units)?;

        let patch = CstPatch::single(PatchOp::UpsertParam {
            name: trimmed_name.to_string(),
            expr: trimmed_expr.to_string(),
        });
        self.apply_cst_patch(patch, format!("Add {trimmed_name} = {trimmed_expr}"))?;
        self.toast = Some((false, format!("Added {trimmed_name} = {trimmed_expr}")));
        Ok(())
    }

    /// Removes an unreferenced named model parameter via `PatchOp::RemoveParam` with full undo/redo.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the parameter does not exist or is referenced by another parameter,
    /// configuration override, or feature property.
    pub fn remove_param(&mut self, name: &str) -> Result<(), AppError> {
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() {
            return Err(AppError::Cli(
                "parameter name must be non-empty".to_string(),
            ));
        }
        self.ensure_history_seeded();
        if !self
            .history
            .doc
            .params()
            .iter()
            .any(|p| p.name == trimmed_name)
        {
            return Err(AppError::Model(ModelError::UnknownParameter(
                trimmed_name.to_string(),
            )));
        }
        for p in self.history.doc.params() {
            if p.name != trimmed_name
                && let Ok(ast) = Expr::parse(&p.expr)
                && ast.referenced_params().contains(trimmed_name)
            {
                return Err(AppError::Cli(format!(
                    "cannot delete '{trimmed_name}': referenced by parameter '{}'",
                    p.name
                )));
            }
        }
        for cfg in self.history.doc.configs() {
            if cfg.param_overrides.contains_key(trimmed_name)
                || cfg.param_overrides.values().any(|v| {
                    Expr::parse(v)
                        .ok()
                        .is_some_and(|ast| ast.referenced_params().contains(trimmed_name))
                })
            {
                return Err(AppError::Cli(format!(
                    "cannot delete '{trimmed_name}': referenced by configuration '{}'",
                    cfg.name
                )));
            }
        }
        for feat in self.history.doc.features() {
            for val in feat.params.values() {
                if let Ok(ast) = Expr::parse(val)
                    && ast.referenced_params().contains(trimmed_name)
                {
                    return Err(AppError::Cli(format!(
                        "cannot delete '{trimmed_name}': referenced by feature '{}'",
                        feat.name
                    )));
                }
            }
        }

        let patch = CstPatch::single(PatchOp::RemoveParam(trimmed_name.to_string()));
        self.apply_cst_patch(patch, format!("Delete {trimmed_name}"))?;
        self.toast = Some((false, format!("Deleted parameter '{trimmed_name}'")));
        Ok(())
    }

    /// Executes real [`CommandHistory`](crate::document::CommandHistory) Undo, mutating `CstDocument`, re-evaluating through
    /// `evaluate_document_with_store` (hitting `ModelStore` cache), and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reverting the inverse patch or re-evaluating fails.
    pub fn undo(&mut self) -> Result<bool, AppError> {
        if self.in_sketch_session()
            && let Some(prev_sk) = self.sketch_undo_stack.pop()
        {
            if let Some((ref mut cur_sk, _)) = self.active_sketch {
                let current_snapshot = cur_sk.clone();
                self.sketch_redo_stack.push(current_snapshot);
                *cur_sk = prev_sk;
            }
            self.selected_sketch_constraint = None;
            self.sketch_dim_edit = None;
            self.refresh_sketch_dof();
            self.toast = Some((
                false,
                format!("Undo sketch edit ({} left)", self.sketch_undo_stack.len()),
            ));
            return Ok(true);
        }
        match self.history.undo()? {
            Some(label) => {
                self.copilot.preview_ghost_bodies.clear();
                if let Some(ref mut pending) = self.copilot.pending_patch {
                    pending.revision_conflict = true;
                }
                self.sync_configs_from_doc();
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    if self.last_eval.is_some() {
                        self.features.clear();
                        self.bodies.clear();
                        self.scene.bodies.clear();
                        self.scene.scalar_legend = None;
                        self.last_eval = None;
                        self.last_eval_digest = None;
                    }
                    self.bump_geometry_revision();
                    #[cfg(not(target_arch = "wasm32"))]
                    self.sync_live_axp_engine();
                }
                self.toast = Some((
                    false,
                    format!(
                        "Undo: {label} ({} left)",
                        self.history.undo_stack.undo_len()
                    ),
                ));
                Ok(true)
            }
            None => {
                self.toast = Some((false, "Nothing to undo".to_string()));
                Ok(false)
            }
        }
    }

    /// Executes real [`CommandHistory`](crate::document::CommandHistory) Redo, re-applying the patch to `CstDocument`,
    /// re-evaluating through `evaluate_document_with_store` (hitting `ModelStore` cache),
    /// and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if re-applying the forward patch or re-evaluating fails.
    pub fn redo(&mut self) -> Result<bool, AppError> {
        if self.in_sketch_session()
            && let Some(next_sk) = self.sketch_redo_stack.pop()
        {
            if let Some((ref mut cur_sk, _)) = self.active_sketch {
                let current_snapshot = cur_sk.clone();
                self.sketch_undo_stack.push(current_snapshot);
                *cur_sk = next_sk;
            }
            self.selected_sketch_constraint = None;
            self.sketch_dim_edit = None;
            self.refresh_sketch_dof();
            self.toast = Some((
                false,
                format!("Redo sketch edit ({} left)", self.sketch_redo_stack.len()),
            ));
            return Ok(true);
        }
        match self.history.redo()? {
            Some(label) => {
                self.copilot.preview_ghost_bodies.clear();
                if let Some(ref mut pending) = self.copilot.pending_patch {
                    pending.revision_conflict = true;
                }
                self.sync_configs_from_doc();
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    if self.last_eval.is_some() {
                        self.features.clear();
                        self.bodies.clear();
                        self.scene.bodies.clear();
                        self.scene.scalar_legend = None;
                        self.last_eval = None;
                        self.last_eval_digest = None;
                    }
                    self.bump_geometry_revision();
                    #[cfg(not(target_arch = "wasm32"))]
                    self.sync_live_axp_engine();
                }
                self.toast = Some((
                    false,
                    format!(
                        "Redo: {label} ({} left)",
                        self.history.undo_stack.redo_len()
                    ),
                ));
                Ok(true)
            }
            None => {
                self.toast = Some((false, "Nothing to redo".to_string()));
                Ok(false)
            }
        }
    }

    pub(super) fn sync_params_from_history(&mut self) {
        let extracted = self
            .history
            .extract_param_rows_for_config(self.active_config_id);
        if !extracted.is_empty()
            || self.history.dirty
            || self.history.undo_stack.undo_len() > 0
            || self.history.undo_stack.redo_len() > 0
        {
            self.params = extracted;
        }
        if let InspectorPanel::FeatureEdit { ref mut fields, .. } = self.inspector {
            for (k, v) in fields.iter_mut() {
                if let Some(p) = self.params.iter().find(|row| &row.name == k) {
                    *v = p.expr.clone();
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Rollback Bar, 3D Gizmo Dragging & Interactive Canvas Sketching
    // -------------------------------------------------------------------------

    /// Moves or clears the parametric rollback cursor via [`PatchOp::SetRollbackCursor`]
    /// and re-evaluates the feature tree.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or re-evaluation fails.
    pub fn set_rollback_cursor(&mut self, feature_id: Option<FeatureId>) -> Result<(), AppError> {
        let patch = CstPatch::single(PatchOp::SetRollbackCursor(feature_id));
        let label = match feature_id {
            Some(fid) => format!("Rollback to Feature {}", fid.0),
            None => "Clear Rollback Cursor".to_string(),
        };
        self.apply_cst_patch(patch, label)?;
        if feature_id.is_none() {
            self.rollback_index = None;
            for f in &mut self.features {
                f.rolled_back = false;
            }
        }
        self.toast = Some((
            false,
            match feature_id {
                Some(fid) => format!("Rolled back to Feature {}", fid.0),
                None => "Rollback cursor cleared (all features active)".to_string(),
            },
        ));
        Ok(())
    }

    /// Renames feature `feature_id` via [`PatchOp::RenameFeature`] and re-evaluates.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the new name is empty, the feature is missing, or patching fails.
    pub fn rename_feature(&mut self, feature_id: FeatureId, name: &str) -> Result<(), AppError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("feature name must not be empty".to_string()));
        }
        let patch = CstPatch::single(PatchOp::RenameFeature {
            feature_id,
            name: trimmed.to_string(),
        });
        self.apply_cst_patch(
            patch,
            format!("Rename Feature {} to {trimmed}", feature_id.0),
        )?;
        self.renaming_feature = None;
        self.toast = Some((false, format!("Renamed feature to `{trimmed}`")));
        Ok(())
    }

    /// Suppresses or unsuppresses `feature_id`, triggering `cascade_dialog` when active dependents exist
    /// and `cascade` is `false`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the feature is missing, blocked without cascade (populates `cascade_dialog`),
    /// or re-evaluation fails.
    pub fn set_feature_suppressed(
        &mut self,
        feature_id: FeatureId,
        suppressed: bool,
        cascade: bool,
    ) -> Result<(), AppError> {
        self.ensure_history_seeded();
        let mut dag = FeatureDag::from_document(&self.history.doc)?;
        match dag.set_suppressed(feature_id, suppressed, cascade) {
            Ok(changed) => {
                self.cascade_dialog = None;
                self.cascade_blocked_feature = None;
                if changed.is_empty() {
                    return Ok(());
                }
                let ops: Vec<PatchOp> = changed
                    .iter()
                    .map(|&fid| PatchOp::SetFeatureSuppressed {
                        feature_id: fid,
                        suppressed,
                    })
                    .collect();
                let verb = if suppressed { "Suppress" } else { "Unsuppress" };
                let feat_label = self
                    .history
                    .doc
                    .features()
                    .iter()
                    .find(|d| d.id == feature_id)
                    .map_or_else(|| format!("Feature {}", feature_id.0), |d| d.name.clone());
                self.apply_cst_patch(CstPatch::new(ops), format!("{verb} {feat_label}"))?;
                self.toast = Some((false, format!("{verb}ed `{feat_label}`")));
                Ok(())
            }
            Err(ModelError::FeatureHasActiveDependents { dependents, .. }) => {
                let blocked_name = self
                    .history
                    .doc
                    .features()
                    .iter()
                    .find(|d| d.id == feature_id)
                    .map_or_else(|| format!("Feature {}", feature_id.0), |d| d.name.clone());
                let dep_labels: Vec<String> = dependents
                    .iter()
                    .map(|fid| {
                        self.history
                            .doc
                            .features()
                            .iter()
                            .find(|d| d.id == *fid)
                            .map_or_else(|| format!("Feature {}", fid.0), |d| d.name.clone())
                    })
                    .collect();
                self.cascade_blocked_feature =
                    Some((feature_id.0, dependents.iter().map(|fid| fid.0).collect()));
                self.cascade_dialog = Some((blocked_name, dep_labels));
                self.bump_scene_revision();
                Ok(())
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Confirms cascading suppression for `self.cascade_blocked_feature` from `cascade_dialog`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no blocked feature is pending or suppression fails.
    pub fn suppress_blocked_dependents(&mut self) -> Result<(), AppError> {
        let Some((blocked_id, _)) = self.cascade_blocked_feature.clone() else {
            self.cascade_dialog = None;
            return Ok(());
        };
        self.set_feature_suppressed(FeatureId(blocked_id), true, true)
    }

    /// Reorders `feature_id` before `before` (or to the end when `None`) via [`PatchOp::MoveFeatureBefore`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reordering violates dependencies or re-evaluation fails.
    pub fn move_feature_before(
        &mut self,
        feature_id: FeatureId,
        before: Option<FeatureId>,
    ) -> Result<(), AppError> {
        if before == Some(feature_id) {
            return Ok(());
        }
        let patch = CstPatch::single(PatchOp::MoveFeatureBefore { feature_id, before });
        let label = format!("Reorder Feature {}", feature_id.0);
        self.apply_cst_patch(patch, label)?;
        self.toast = Some((false, format!("Reordered Feature {}", feature_id.0)));
        Ok(())
    }

    /// Toggles collapsed/expanded child-row visibility for `feature_id` in the Features tree.
    pub fn toggle_feature_expanded(&mut self, feature_id: u64) {
        if !self.collapsed_features.remove(&feature_id) {
            self.collapsed_features.insert(feature_id);
        }
        self.bump_scene_revision();
    }
}
