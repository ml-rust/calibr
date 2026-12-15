//! `StudioState` family-table configuration actions.

use calibr::model::{ConfigId, Configuration, CstPatch, FamilyTable, PatchOp};

use super::{ParamRow, StudioState};
use crate::document::format_param_quantity;
use crate::error::AppError;

impl StudioState {
    /// Cycles to the next `FamilyTable` configuration in `self.configs`, applies its parameter
    /// overrides to the CST document, and re-evaluates live via `evaluate_document_with_store`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if applying parameter overrides or re-evaluation fails.
    pub fn cycle_active_config(&mut self) -> Result<String, AppError> {
        if self.configs.len() <= 1 {
            return Ok(self.active_config.clone());
        }
        let idx = self
            .configs
            .iter()
            .position(|c| c == &self.active_config)
            .unwrap_or(0);
        let next_name = self.configs[(idx + 1) % self.configs.len()].clone();
        self.apply_config(&next_name)
    }

    pub(super) fn sync_configs_from_doc(&mut self) {
        let doc_cfgs = self.history.doc.configs();
        if !doc_cfgs.is_empty() {
            self.configs = doc_cfgs.iter().map(|c| c.name.clone()).collect();
            let active_id = self.history.doc.header().active_config;
            if let Some(cid) = active_id
                && let Some(found) = doc_cfgs.iter().find(|c| c.id == cid)
            {
                self.active_config = found.name.clone();
                self.active_config_id = Some(cid);
            } else if let Some(first) = doc_cfgs.first() {
                self.active_config = first.name.clone();
                self.active_config_id = Some(first.id);
            }
        } else {
            self.configs = vec!["Default".to_string()];
            self.active_config = "Default".to_string();
            self.active_config_id = None;
        }
    }

    /// Resolves and activates configuration `config_name` via [`FamilyTable::resolve`],
    /// updates `active_config` in the CST document, and re-evaluates live B-Rep geometry.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the configuration is unknown, resolution fails, or evaluation fails.
    pub fn apply_config(&mut self, config_name: &str) -> Result<String, AppError> {
        self.ensure_history_seeded();
        let family = FamilyTable::from_document(&self.history.doc)?;
        let target_cfg = family
            .configs
            .values()
            .find(|c| c.name.eq_ignore_ascii_case(config_name.trim()))
            .cloned()
            .ok_or_else(|| {
                AppError::Cli(format!(
                    "configuration '{config_name}' not found in FamilyTable"
                ))
            })?;

        let resolved = family.resolve(&self.history.doc, Some(target_cfg.id))?;
        self.active_config = target_cfg.name.clone();
        self.active_config_id = Some(target_cfg.id);

        let patch = CstPatch::single(PatchOp::SetActiveConfig(Some(target_cfg.id)));
        self.history
            .apply_patch(patch, format!("Config {}", target_cfg.name))?;
        self.copilot.preview_ghost_bodies.clear();
        if let Some(pending) = self.copilot.pending_patch.as_mut() {
            pending.revision_conflict = true;
        }
        self.sync_configs_from_doc();

        // Reflect resolved FamilyTable parameter values in the sidebar parameter table.
        let doc_units = self.history.doc.header().units;
        self.params = self
            .history
            .doc
            .params()
            .into_iter()
            .map(|p| {
                let expr = target_cfg
                    .param_overrides
                    .get(&p.name)
                    .cloned()
                    .unwrap_or_else(|| p.expr.clone());
                let value = resolved.parameters.get(&p.name).map_or_else(
                    || expr.clone(),
                    |q| format_param_quantity(&expr, q, doc_units),
                );
                ParamRow {
                    name: p.name.clone(),
                    expr,
                    value,
                    error: None,
                }
            })
            .collect();

        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        } else {
            self.bump_geometry_revision();
        }
        self.toast = Some((false, format!("Configuration: {}", self.active_config)));
        Ok(self.active_config.clone())
    }

    /// Creates or updates a [`Configuration`] entry in the CST document via `PatchOp::UpsertConfig`
    /// with full undo/redo support, optionally activating it immediately.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the configuration name is empty, duplicate, or fails evaluation.
    pub fn upsert_design_table_config(
        &mut self,
        config: Configuration,
        activate: bool,
    ) -> Result<ConfigId, AppError> {
        let trimmed_name = config.name.trim().to_string();
        if trimmed_name.is_empty() {
            return Err(AppError::Cli(
                "configuration name must be non-empty".to_string(),
            ));
        }
        self.ensure_history_seeded();
        let existing_conflict = self
            .history
            .doc
            .configs()
            .into_iter()
            .any(|c| c.id != config.id && c.name.eq_ignore_ascii_case(&trimmed_name));
        if existing_conflict {
            return Err(AppError::Cli(format!(
                "configuration '{trimmed_name}' already exists"
            )));
        }

        let mut normalized = config;
        normalized.name = trimmed_name;
        let cid = normalized.id;
        let cfg_name = normalized.name.clone();

        // Validate parameter overrides against current document parameters before patching.
        let mut staged = self.history.doc.clone();
        let mut ops = vec![PatchOp::UpsertConfig(Box::new(normalized))];
        if activate {
            ops.push(PatchOp::SetActiveConfig(Some(cid)));
        }
        let preview_patch = CstPatch::new(ops.clone());
        staged.apply_patch(&preview_patch)?;
        let table = FamilyTable::from_document(&staged)?;
        let _ = table.resolve(&staged, Some(cid))?;

        let patch = CstPatch::new(ops);
        self.history
            .apply_patch(patch, format!("Design Table: {cfg_name}"))?;
        self.copilot.preview_ghost_bodies.clear();
        if let Some(pending) = self.copilot.pending_patch.as_mut() {
            pending.revision_conflict = true;
        }
        self.sync_configs_from_doc();
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        } else {
            self.bump_geometry_revision();
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        self.toast = Some((false, format!("Updated configuration '{cfg_name}'")));
        Ok(cid)
    }

    /// Removes a non-active [`Configuration`] entry from the FamilyTable via `PatchOp::RemoveConfig`
    /// with full undo/redo support.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the configuration is active, missing, or only one configuration exists.
    pub fn remove_design_table_config(&mut self, config_id: ConfigId) -> Result<(), AppError> {
        self.ensure_history_seeded();
        let cfgs = self.history.doc.configs();
        if cfgs.len() <= 1 {
            return Err(AppError::Cli(
                "cannot remove the only remaining configuration".to_string(),
            ));
        }
        if self.active_config_id == Some(config_id)
            || self.history.doc.header().active_config == Some(config_id)
        {
            return Err(AppError::Cli(
                "switch to another configuration before deleting the active row".to_string(),
            ));
        }
        let patch = CstPatch::single(PatchOp::RemoveConfig(config_id));
        self.apply_cst_patch(patch, format!("Remove Config #{}", config_id.0))?;
        self.sync_configs_from_doc();
        self.sync_params_from_history();
        self.toast = Some((false, format!("Removed configuration #{}", config_id.0)));
        Ok(())
    }
}
