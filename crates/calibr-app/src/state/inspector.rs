//! `StudioState` inspector panel actions and anchor formatting helpers.

use std::collections::BTreeMap;

use cadr::brep::LocalRole;
use calibr::assembly::InstanceId;
use calibr::model::{
    BodyId, CstItem, Dimension, Expr, ModelError, ParameterTable, Quantity, Unit, to_unit,
};

use super::{DimHudState, InspectorPanel, StudioState, explode_axis_from_label};
use crate::error::AppError;

impl StudioState {
    /// Toggles or opens `InspectorPanel::FeatureEdit` (`Ctrl+1` and RMB `Edit Feature`).
    pub fn toggle_feature_inspector(&mut self) {
        self.text_input_focused = false;
        if self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
            return;
        }
        if self.inspector.is_docked() {
            self.inspector = InspectorPanel::Hidden;
            return;
        }
        self.open_feature_inspector();
    }

    /// Opens `InspectorPanel::FeatureEdit` populated from the selected feature or document parameters.
    pub fn open_feature_inspector(&mut self) {
        self.ensure_history_seeded();
        let title = self.features.iter().find(|f| f.is_selected).map_or_else(
            || "Edit Parameters".to_string(),
            |f| format!("Edit {}", f.label),
        );
        let fields: Vec<(String, String)> = if !self.params.is_empty() {
            self.params
                .iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect()
        } else {
            self.history
                .extract_param_rows()
                .into_iter()
                .map(|p| (p.name, p.expr))
                .collect()
        };
        self.inspector = InspectorPanel::FeatureEdit {
            title,
            fields,
            mode_chips: vec![
                ("Symmetric".to_string(), false),
                ("Merge".to_string(), true),
            ],
        };
    }

    /// Opens the floating viewport numeric/expression HUD from active inspector or parameter rows.
    pub fn open_dim_hud(&mut self) {
        let (title, fields) = match &self.inspector {
            InspectorPanel::FeatureEdit { title, fields, .. } if !fields.is_empty() => {
                (title.clone(), fields.clone())
            }
            _ => {
                self.ensure_history_seeded();
                let rows = if !self.params.is_empty() {
                    self.params
                        .iter()
                        .take(4)
                        .map(|p| (p.name.clone(), p.expr.clone()))
                        .collect()
                } else {
                    self.history
                        .extract_param_rows()
                        .into_iter()
                        .take(4)
                        .map(|p| (p.name, p.expr))
                        .collect()
                };
                ("Quick Dimensions".to_string(), rows)
            }
        };
        if !fields.is_empty() {
            self.dim_hud = Some(DimHudState {
                title,
                fields,
                active_idx: 0,
            });
        }
    }

    /// Commits all fields in `self.dim_hud` through [`CommandHistory`](crate::document::CommandHistory) and closes the HUD.
    pub fn commit_dim_hud(&mut self) {
        let Some(hud) = self.dim_hud.take() else {
            return;
        };
        if self.inspector == InspectorPanel::ExplodedView {
            for (name, expr) in hud.fields {
                if name.eq_ignore_ascii_case("distance") {
                    let trimmed = expr.trim();
                    let mut expr_slice = trimmed.to_string();
                    let mut axis_found: Option<&'static str> = None;
                    for lbl in ["+X", "-X", "+Y", "-Y", "+Z", "-Z"] {
                        let paren = format!("({lbl})");
                        if trimmed.contains(&paren) {
                            axis_found = Some(lbl);
                            expr_slice = trimmed.replace(&paren, "");
                            break;
                        }
                        if let Some(stripped) = trimmed.strip_suffix(lbl)
                            && stripped.chars().last().is_some_and(char::is_whitespace)
                        {
                            axis_found = Some(lbl);
                            expr_slice = stripped.to_string();
                            break;
                        }
                    }
                    if let Ok(dist) = self.eval_inline_length_mm(&expr_slice)
                        && dist.is_finite()
                        && dist >= 0.0
                    {
                        let axis_str = axis_found.unwrap_or(self.explode_draft_axis.as_str());
                        let axis = explode_axis_from_label(axis_str);
                        let bid = self
                            .explode_draft_body_id
                            .unwrap_or_else(|| self.active_body_id().0);
                        self.add_or_update_explode_step(bid, axis, dist);
                        self.toast = Some((
                            false,
                            format!("Explode step updated: Body {bid} ({dist:.1} mm)"),
                        ));
                    }
                }
            }
            return;
        }
        let env = self.active_param_env();
        let mut applied = 0_usize;
        let mut last_err: Option<AppError> = None;
        for (name, expr) in hud.fields {
            let trimmed_name = name.trim();
            let resolved_expr = self.resolve_dim_hud_param_expr(trimmed_name, &expr, &env);
            match self.apply_param_edit(trimmed_name, &resolved_expr) {
                Ok(()) => applied += 1,
                Err(err) => last_err = Some(err),
            }
        }
        if applied > 0 {
            self.toast = Some((false, format!("Applied {applied} dimension edits")));
        } else if let Some(err) = last_err {
            self.toast = Some((true, format!("{err}")));
        }
    }

    fn active_param_env(&self) -> BTreeMap<String, Quantity> {
        let mut raw_map = BTreeMap::new();
        for item in self.history.doc.items() {
            if let CstItem::Param(p) = item {
                raw_map.insert(p.name.clone(), p.expr.clone());
            }
        }
        for row in &self.params {
            if !row.name.is_empty() && !row.expr.is_empty() {
                raw_map.insert(row.name.clone(), row.expr.clone());
            }
        }
        if let Ok(table) = ParameterTable::from_exprs(&raw_map) {
            return table.values().clone();
        }
        let mut fallback = BTreeMap::new();
        for (name, expr_text) in raw_map {
            if let Ok(parsed) = Expr::parse(&expr_text)
                && let Ok(qty) = parsed.eval(&fallback)
            {
                fallback.insert(name, qty);
            }
        }
        fallback
    }

    /// Evaluates an inline math and unit expression (for example `"1in + 4.6mm"` or `"width * 0.5"`)
    /// against the active [`ParameterTable`] environment in millimeters, falling back to plain `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, has incompatible dimensions, or fails parsing.
    pub fn eval_inline_length_mm(&self, raw: &str) -> Result<f64, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty numeric expression".to_string()));
        }
        let env = self.active_param_env();
        match Expr::parse(trimmed).and_then(|expr| expr.eval(&env)) {
            Ok(qty) => {
                let val = if qty.dim == Dimension::LENGTH {
                    to_unit(qty, Unit::Mm)?
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    return Err(AppError::Model(ModelError::DimensionMismatch {
                        expected: Dimension::LENGTH.to_string(),
                        actual: qty.dim.to_string(),
                    }));
                };
                if val.is_finite() {
                    Ok(val)
                } else {
                    Err(AppError::Model(ModelError::NonFiniteValue))
                }
            }
            Err(expr_err) => {
                if let Ok(plain) = trimmed.parse::<f64>()
                    && plain.is_finite()
                {
                    return Ok(plain);
                }
                Err(expr_err.into())
            }
        }
    }

    fn resolve_dim_hud_param_expr(
        &self,
        name: &str,
        raw: &str,
        env: &BTreeMap<String, Quantity>,
    ) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return raw.to_string();
        }
        let target_dim = env.get(name).map(|q| q.dim);
        if let Ok(parsed) = Expr::parse(trimmed) {
            let refs = parsed.referenced_params();
            let self_ref = refs.contains(name);
            if let Ok(qty) = parsed.eval(env) {
                if qty.dim == Dimension::LENGTH {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(mm) = to_unit(qty, Unit::Mm) {
                        return format_unit_scalar(mm, "mm");
                    }
                } else if qty.dim == Dimension::ANGLE {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(deg) = to_unit(qty, Unit::Deg) {
                        return format_unit_scalar(deg, "deg");
                    }
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    if target_dim == Some(Dimension::LENGTH) {
                        return format_unit_scalar(qty.value, "mm");
                    }
                    if target_dim == Some(Dimension::ANGLE) {
                        return format_unit_scalar(qty.value, "deg");
                    }
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    return format_plain_scalar(qty.value);
                } else if !self_ref {
                    return trimmed.to_string();
                }
            }
        } else if let Ok(plain) = trimmed.parse::<f64>()
            && plain.is_finite()
        {
            if target_dim == Some(Dimension::LENGTH) {
                return format_unit_scalar(plain, "mm");
            }
            if target_dim == Some(Dimension::ANGLE) {
                return format_unit_scalar(plain, "deg");
            }
            return format_plain_scalar(plain);
        }
        trimmed.to_string()
    }

    /// Toggles isolating `body_id` (hiding all other bodies) or restores pre-isolation visibility
    /// for all bodies without clobbering previously hidden bodies.
    pub fn toggle_isolate_body(&mut self, body_id: BodyId) {
        if self.isolated_body == Some(body_id) {
            self.isolated_body = None;
            self.isolated_instance = None;
            for (&bid, b) in &mut self.scene.bodies {
                b.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            for row in &mut self.bodies {
                let bid = BodyId(row.id);
                row.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            self.pre_isolation_visibility.clear();
            self.toast = Some((false, "Exited isolate mode".to_string()));
            self.bump_geometry_revision();
        } else {
            self.set_isolated_body_internal(body_id, None, format!("Isolated Body {}", body_id.0));
        }
    }

    /// Isolates assembly `instance_id` (`BodyId(instance_id.0)`), preserving prior per-body
    /// visibility flags for restoration when exiting isolate mode.
    pub fn isolate_assembly_instance(&mut self, instance_id: InstanceId) {
        let body_id = BodyId(instance_id.0);
        if !self.scene.bodies.contains_key(&body_id)
            && !self.bodies.iter().any(|row| BodyId(row.id) == body_id)
        {
            self.toast = Some((
                true,
                format!("Assembly instance {} not found in scene", instance_id.0),
            ));
            return;
        }
        self.set_isolated_body_internal(
            body_id,
            Some(instance_id),
            format!("Isolated Instance {}", instance_id.0),
        );
    }

    fn set_isolated_body_internal(
        &mut self,
        body_id: BodyId,
        instance_id: Option<InstanceId>,
        toast_msg: String,
    ) {
        if self.isolated_body.is_none() {
            self.pre_isolation_visibility.clear();
            for (&bid, body) in &self.scene.bodies {
                self.pre_isolation_visibility.insert(bid, body.visible);
            }
            for row in &self.bodies {
                self.pre_isolation_visibility
                    .entry(BodyId(row.id))
                    .or_insert(row.visible);
            }
        }
        self.isolated_body = Some(body_id);
        self.isolated_instance = instance_id;
        for (&bid, b) in &mut self.scene.bodies {
            b.visible = bid == body_id;
        }
        for row in &mut self.bodies {
            row.visible = BodyId(row.id) == body_id;
        }
        self.toast = Some((false, toast_msg));
        self.bump_geometry_revision();
    }
}

fn format_plain_scalar(value: f64) -> String {
    if !value.is_finite() || value == 0.0 {
        return "0".to_string();
    }
    if value.abs() < 1e-7 || value.abs() >= 1e12 {
        return format!("{value}");
    }
    let mut out = format!("{value:.9}");
    if out.contains('.') {
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
    }
    if out == "-0" { "0".to_string() } else { out }
}

fn format_unit_scalar(value: f64, unit: &str) -> String {
    format!("{} {unit}", format_plain_scalar(value))
}

pub(super) fn format_persistent_ref_anchor(pref: &cadr::brep::PersistentRef) -> String {
    let kind_str = match pref.kind {
        cadr::brep::EntityKind::Face => "face",
        cadr::brep::EntityKind::Edge => "edge",
        cadr::brep::EntityKind::Vertex => "vertex",
    };
    let role_str = match pref.role {
        LocalRole::CapStart { .. } => "cap_start".to_string(),
        LocalRole::CapEnd { .. } => "cap_end".to_string(),
        LocalRole::Side { index } => format!("side_{index}"),
        LocalRole::Body { index } => format!("body_{index}"),
        LocalRole::Seam { index } => format!("seam_{index}"),
        LocalRole::Apex { index } => format!("apex_{index}"),
        LocalRole::Blend { index } => format!("blend_{index}"),
        LocalRole::Corner { index } => format!("corner_{index}"),
        LocalRole::Intersection {
            a_slot,
            b_slot,
            branch,
        } => format!("ix_{a_slot}_{b_slot}_{branch}"),
        LocalRole::Semantic { namespace, code } => format!("sem_{namespace}_{code}"),
    };
    format!(
        "{kind_str}:{}:{}:{role_str}:{}",
        pref.origin.feature_id, pref.origin.step, pref.split_index
    )
}
