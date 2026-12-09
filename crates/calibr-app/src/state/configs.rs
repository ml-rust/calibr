//! `StudioState` family-table configuration actions.

use calibr::model::{ConfigId, Configuration, CstPatch, FamilyTable, PatchOp};

use super::{ParamRow, StudioState};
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
            self.active_config_id = None;
        }
    }

    fn ensure_family_table_seeded(&mut self) {
        if !self.history.doc.configs().is_empty() {
            return;
        }
        let std_cfg = Configuration::new(ConfigId(1), "Standard");
        let mut heavy_cfg = Configuration::new(ConfigId(2), "Heavy-Duty");
        let mut light_cfg = Configuration::new(ConfigId(3), "Lightweight");
        for p in self.history.doc.params() {
            let lower = p.name.to_ascii_lowercase();
            if (lower.contains("height") || lower.contains("thickness") || lower.contains("wall"))
                && let Some(num) = p
                    .expr
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
            {
                heavy_cfg
                    .param_overrides
                    .insert(p.name.clone(), format!("{:.2} mm", (num * 1.5).max(1.0)));
                light_cfg
                    .param_overrides
                    .insert(p.name.clone(), format!("{:.2} mm", (num * 0.65).max(1.0)));
            }
        }
        let patch = CstPatch::new(vec![
            PatchOp::UpsertConfig(Box::new(std_cfg)),
            PatchOp::UpsertConfig(Box::new(heavy_cfg)),
            PatchOp::UpsertConfig(Box::new(light_cfg)),
        ]);
        let _ = self.history.doc.apply_patch(&patch);
    }

    /// Resolves and activates configuration `config_name` via [`FamilyTable::resolve`],
    /// updates `active_config` in the CST document, and re-evaluates live B-Rep geometry.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the configuration is unknown, resolution fails, or evaluation fails.
    pub fn apply_config(&mut self, config_name: &str) -> Result<String, AppError> {
        self.ensure_history_seeded();
        self.ensure_family_table_seeded();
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
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();

        // Reflect resolved FamilyTable parameter values in the sidebar parameter table.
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
                let value = resolved
                    .parameters
                    .get(&p.name)
                    .map_or_else(|| expr.clone(), |q| format!("{:.3}", q.value));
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
}
