//! `StudioState` sheet-metal actions.

use std::collections::BTreeMap;

use calibr::features::FlatPattern;
use calibr::model::{CstPatch, FeatureDecl, FeatureId, PatchOp};

use super::{InspectorPanel, StudioState};
use crate::error::AppError;

impl StudioState {
    // -------------------------------------------------------------------------
    // SheetMetal Workspace Actions
    // -------------------------------------------------------------------------

    /// Appends a real `sheet_base_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange(&mut self) -> Result<FeatureId, AppError> {
        self.sheet_base_flange_with(100.0, 60.0, 2.0, 0.44)
    }

    /// Appends a parameterized `sheet_base_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange_with(
        &mut self,
        width_mm: f64,
        depth_mm: f64,
        thickness_mm: f64,
        k_factor: f64,
    ) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Base Flange {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert("width".to_string(), format!("{width_mm:.2} mm"));
        params.insert("depth".to_string(), format!("{depth_mm:.2} mm"));
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert("k_factor".to_string(), format!("{k_factor:.3}"));
        let mut decl =
            FeatureDecl::new(fid, "sheet_base_flange", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: self.insert_before_feature(),
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Added {label} ({width_mm:.0}×{depth_mm:.0}×{thickness_mm:.1} mm)"),
        ));
        Ok(fid)
    }

    /// Appends a real `sheet_edge_flange` CST feature on the active sheet-metal body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_edge_flange(&mut self) -> Result<FeatureId, AppError> {
        self.sheet_edge_flange_with("right", 25.0, 90.0, 2.0)
    }

    /// Appends a parameterized `sheet_edge_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_edge_flange_with(
        &mut self,
        edge: &str,
        length_mm: f64,
        angle_deg: f64,
        radius_mm: f64,
    ) -> Result<FeatureId, AppError> {
        let has_base = self
            .history
            .doc
            .features()
            .iter()
            .any(|f| f.kind.eq_ignore_ascii_case("sheet_base_flange"));
        let target_body = if has_base {
            self.history
                .doc
                .features()
                .iter()
                .rev()
                .find(|f| f.kind.eq_ignore_ascii_case("sheet_base_flange"))
                .and_then(|f| f.body)
                .unwrap_or_else(|| self.active_body_id())
        } else {
            let _ = self.sheet_base_flange()?;
            self.active_body_id()
        };

        let fid = self.next_feature_id();
        let label = format!("Edge Flange {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let norm_edge = match edge.trim().to_ascii_lowercase().as_str() {
            "left" => "left",
            "front" => "front",
            "back" => "back",
            _ => "right",
        };
        let mut params = BTreeMap::new();
        params.insert("edge".to_string(), norm_edge.to_string());
        params.insert("length".to_string(), format!("{length_mm:.2} mm"));
        params.insert("angle".to_string(), format!("{angle_deg:.2} deg"));
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        let mut decl = FeatureDecl::new(fid, "sheet_edge_flange", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: self.insert_before_feature(),
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Added {label} ({length_mm:.0} mm @ {angle_deg:.0}°)"),
        ));
        Ok(fid)
    }

    /// Returns the real evaluated flat pattern from `PartEvaluation.flat_patterns` (auto-creating
    /// a parametric sheet-metal base + edge flange if the document has no sheet-metal body yet).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or unfolding fails.
    pub fn sheet_unfold_flat_pattern(&mut self) -> Result<FlatPattern, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let has_flat = self
            .last_eval
            .as_ref()
            .is_some_and(|ev| !ev.flat_patterns.is_empty());
        if !has_flat {
            let _ = self.sheet_edge_flange()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated sheet-metal document".to_string()))?;
        let target_bid = self.active_body_id();
        let flat = eval
            .flat_patterns
            .get(&target_bid)
            .or_else(|| eval.flat_patterns.values().next())
            .cloned()
            .ok_or_else(|| {
                AppError::Render("no evaluated sheet-metal flat pattern found".to_string())
            })?;

        let [fw, fh] = flat.bounding_rect_mm;
        let n_bends = flat.bend_lines.len();
        self.inspector = InspectorPanel::FeatureEdit {
            title: "Sheet Metal Flat Pattern".to_string(),
            fields: vec![
                ("Flat Width".to_string(), format!("{fw:.2} mm")),
                ("Flat Height".to_string(), format!("{fh:.2} mm")),
                ("Bend Lines".to_string(), format!("{n_bends}")),
                (
                    "Cut Length".to_string(),
                    format!("{:.2} mm", flat.total_cut_length_mm),
                ),
            ],
            mode_chips: vec![("Evaluated".to_string(), true)],
        };
        self.sketch_dof_label = format!("Flat Blank: {fw:.1}×{fh:.1} mm · {n_bends} bends");
        self.toast = Some((
            false,
            format!("Unfolded flat pattern: {fw:.2} × {fh:.2} mm ({n_bends} bends)"),
        ));
        self.bump_sketch_revision();
        Ok(flat)
    }
}
