//! Core [`StudioAction`] dispatch entrypoints on [`StudioState`].

use std::sync::Arc;

use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::sim::{RemoteCoupling, TorqueCoupling};
use calibr::sketch::SketchConstraint;
use calibr::view::NavPreset;
use calibr_axp::{ActivityPhase, ActorKind, StudioAction, StudioActionResult};
use matlr::MaterialRegistry;
use serde_json::json;

use super::super::{
    InspectorPanel, SimBrowserSelection, SimLoadDirection, SimLoadItem, SimLoadKind,
    SimMeshControlItem, SimSetupTab, SimSupportItem, SimSupportKind, StudioState, WorkspaceMode,
};
use super::helpers::{
    canonical_export_format, cross3, norm3, parse_bool_flag, parse_copilot_playbook,
    parse_copilot_tab, parse_feature_builder_kind, parse_maker_shape, parse_shading_mode,
    parse_sketch_tool, parse_standard_view, parse_workspace_mode, parse_workspace_profile,
    resolve_axp_sim_target,
};
use crate::automation::build_studio_automation_state;
use crate::components::tool_strip::{execute_toolbar_action, resolve_toolbar_spec};
use crate::document::export_scene_with_eval_and_meshes;
use crate::error::AppError;

impl StudioState {
    /// Dispatches a [`StudioAction`] on behalf of an external/AXP controller, synchronizing
    /// automation state, publishing an [`ActivityEvent`](calibr_axp::ActivityEvent), and
    /// returning a [`StudioActionResult`] carrying the fresh [`StudioAutomationState`](calibr_axp::StudioAutomationState).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the action payload is invalid or the underlying CAD operation fails.
    pub fn dispatch_action(
        &mut self,
        action: &StudioAction,
    ) -> Result<StudioActionResult, AppError> {
        self.dispatch_action_as(action, ActorKind::ExternalController)
    }

    /// Dispatches a [`StudioAction`] triggered by direct local GUI interaction (`ActorKind::Human`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the action payload is invalid or the underlying CAD operation fails.
    pub fn dispatch_human_action(
        &mut self,
        action: &StudioAction,
    ) -> Result<StudioActionResult, AppError> {
        self.dispatch_action_as(action, ActorKind::Human)
    }

    /// Dispatches a [`StudioAction`] attributed to `actor`, returning a fresh [`StudioActionResult`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the action parameters are invalid or the CAD mutation fails.
    pub fn dispatch_action_as(
        &mut self,
        action: &StudioAction,
        actor: ActorKind,
    ) -> Result<StudioActionResult, AppError> {
        let (summary, data) = match action {
            StudioAction::WorkspaceSet { workspace } => {
                let mode = parse_workspace_mode(workspace)?;
                self.set_workspace(mode);
                (
                    format!("Workspace set to {}", mode.label()),
                    json!({ "workspace": mode.label() }),
                )
            }
            StudioAction::ProfileSet { profile } => {
                let prof = parse_workspace_profile(profile)?;
                self.set_profile(prof);
                (
                    format!("Profile set to {}", prof.label()),
                    json!({
                        "profile": prof.label(),
                        "nav_preset": self.nav_preset.label(),
                    }),
                )
            }
            StudioAction::ProfileCycle => {
                self.cycle_profile();
                (
                    format!("Profile cycled to {}", self.active_profile.label()),
                    json!({
                        "profile": self.active_profile.label(),
                        "nav_preset": self.nav_preset.label(),
                    }),
                )
            }
            StudioAction::ConfigCycle => {
                let next = self.cycle_active_config()?;
                (
                    format!("Configuration active: {next}"),
                    json!({ "config": next }),
                )
            }
            StudioAction::ToolInvoke { label } => {
                let spec = resolve_toolbar_spec(
                    self.active_profile,
                    self.workspace,
                    !self.mesh_bodies.is_empty(),
                    label,
                )
                .ok_or_else(|| AppError::Cli(format!("unknown toolbar tool '{label}'")))?;
                execute_toolbar_action(self, spec.label, spec.icon)?;
                (
                    format!("Invoked tool: {}", spec.label),
                    json!({
                        "label": spec.label,
                        "workspace": self.workspace.label(),
                        "profile": self.active_profile.label(),
                    }),
                )
            }
            StudioAction::SketchEnterTool { tool } => {
                let icon = parse_sketch_tool(tool)?;
                self.enter_sketch_tool(icon);
                (
                    format!("Entered sketch tool: {tool}"),
                    json!({
                        "tool": tool,
                        "workspace": self.workspace.label(),
                    }),
                )
            }
            StudioAction::SketchDrawLine { start, end } => {
                if !start.iter().chain(end.iter()).all(|v| v.is_finite()) {
                    return Err(AppError::Cli(
                        "SketchDrawLine coordinates must be finite".to_owned(),
                    ));
                }
                let len = (end[0] - start[0]).hypot(end[1] - start[1]);
                if len <= 1e-6 {
                    return Err(AppError::Cli(
                        "SketchDrawLine start and end must be distinct".to_owned(),
                    ));
                }
                let seg_id = {
                    let sketch = self.ensure_active_sketch();
                    sketch.add_line(*start, *end, false, false)?
                };
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Sketch: drew line ({len:.1} mm)")));
                (
                    format!("Drew sketch line ({len:.1} mm)"),
                    json!({ "segment_id": seg_id.0, "length_mm": len }),
                )
            }
            StudioAction::SketchDrawRect { min, max } => {
                if !min.iter().chain(max.iter()).all(|v| v.is_finite()) {
                    return Err(AppError::Cli(
                        "SketchDrawRect coordinates must be finite".to_owned(),
                    ));
                }
                let x0 = min[0].min(max[0]);
                let x1 = min[0].max(max[0]);
                let y0 = min[1].min(max[1]);
                let y1 = min[1].max(max[1]);
                let w = x1 - x0;
                let h = y1 - y0;
                if w <= 1e-6 || h <= 1e-6 {
                    return Err(AppError::Cli(
                        "SketchDrawRect requires non-zero width and height".to_owned(),
                    ));
                }
                let (s0, s1, s2, s3) = {
                    let sketch = self.ensure_active_sketch();
                    let s0 = sketch.add_line([x0, y0], [x1, y0], false, false)?;
                    let s1 = sketch.add_line([x1, y0], [x1, y1], false, false)?;
                    let s2 = sketch.add_line([x1, y1], [x0, y1], false, false)?;
                    let s3 = sketch.add_line([x0, y1], [x0, y0], false, false)?;
                    let _ = sketch.add_constraint(SketchConstraint::Horizontal(s0));
                    let _ = sketch.add_constraint(SketchConstraint::Vertical(s1));
                    let _ = sketch.add_constraint(SketchConstraint::Horizontal(s2));
                    let _ = sketch.add_constraint(SketchConstraint::Vertical(s3));
                    (s0, s1, s2, s3)
                };
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Sketch: drew rectangle {w:.1}×{h:.1} mm")));
                (
                    format!("Drew sketch rectangle {w:.1}×{h:.1} mm"),
                    json!({
                        "width_mm": w,
                        "height_mm": h,
                        "segments": [s0.0, s1.0, s2.0, s3.0],
                    }),
                )
            }
            StudioAction::SketchDrawCircle { center, radius } => {
                if !center.iter().all(|v| v.is_finite()) || !radius.is_finite() || *radius <= 1e-6 {
                    return Err(AppError::Cli(
                        "SketchDrawCircle requires finite center and positive radius".to_owned(),
                    ));
                }
                let seg_id = {
                    let sketch = self.ensure_active_sketch();
                    sketch.add_circle(*center, *radius, false, false)?
                };
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Sketch: drew circle R{radius:.1} mm")));
                (
                    format!("Drew sketch circle R{radius:.1} mm"),
                    json!({ "segment_id": seg_id.0, "radius_mm": radius }),
                )
            }
            StudioAction::SketchDrawArc {
                center,
                radius,
                start_angle,
                sweep_angle,
            } => {
                if !center.iter().all(|v| v.is_finite())
                    || !radius.is_finite()
                    || *radius <= 1e-6
                    || !start_angle.is_finite()
                    || !sweep_angle.is_finite()
                    || sweep_angle.abs() <= 1e-6
                {
                    return Err(AppError::Cli(
                        "SketchDrawArc requires finite center, positive radius, and non-zero sweep"
                            .to_owned(),
                    ));
                }
                let seg_id = {
                    let sketch = self.ensure_active_sketch();
                    sketch.add_arc(*center, *radius, *start_angle, *sweep_angle, false, false)?
                };
                self.refresh_sketch_dof();
                self.toast = Some((false, format!("Sketch: drew arc R{radius:.1} mm")));
                (
                    format!("Drew sketch arc R{radius:.1} mm"),
                    json!({
                        "segment_id": seg_id.0,
                        "radius_mm": radius,
                        "start_angle": start_angle,
                        "sweep_angle": sweep_angle,
                    }),
                )
            }
            StudioAction::SketchCancel => {
                let cleared = self.cancel_sketch_draw_or_tool();
                (
                    if cleared {
                        "Canceled active sketch draw/tool".to_owned()
                    } else {
                        "No active sketch tool to cancel".to_owned()
                    },
                    json!({ "cleared": cleared }),
                )
            }
            StudioAction::FeatureBuilderOpen { kind } => {
                let fb_kind = parse_feature_builder_kind(kind)?;
                self.open_feature_builder(fb_kind);
                (
                    format!("Opened {} builder", fb_kind.title()),
                    json!({ "kind": fb_kind.title() }),
                )
            }
            StudioAction::FeatureBuilderSetParam { key, value } => {
                let InspectorPanel::FeatureBuilder(fb) = &mut self.inspector else {
                    return Err(AppError::Cli(
                        "no Feature Builder inspector is currently open".to_owned(),
                    ));
                };
                match key.trim().to_ascii_lowercase().as_str() {
                    "primary" => fb.primary_value = value.clone(),
                    "secondary" => fb.secondary_value = value.clone(),
                    "tertiary" => fb.tertiary_value = value.clone(),
                    "symmetric" | "through_all" => {
                        fb.symmetric = parse_bool_flag(value)?;
                    }
                    "merge" => {
                        fb.merge = parse_bool_flag(value)?;
                    }
                    "edge_mode" => {
                        let norm = value.trim().to_ascii_lowercase();
                        if !matches!(norm.as_str(), "sharp" | "selected" | "all") {
                            return Err(AppError::Cli(format!(
                                "invalid edge_mode '{value}'; expected sharp, selected, or all"
                            )));
                        }
                        fb.edge_mode = norm;
                    }
                    "end_condition" => fb.end_condition = value.clone(),
                    "offset_from_surface" | "surface_offset" => {
                        fb.offset_from_surface_mm = value.clone();
                    }
                    "draft_angle" | "draft_deg" => fb.draft_angle_deg = value.clone(),
                    "thin_feature" => fb.thin_feature = parse_bool_flag(value)?,
                    "thin_wall" | "thin_wall_mm" => fb.thin_wall_mm = value.clone(),
                    "direction2" | "direction2_enabled" => {
                        fb.direction2_enabled = parse_bool_flag(value)?;
                    }
                    "direction2_distance" | "distance2" => fb.direction2_distance = value.clone(),
                    "tangent_chain" => fb.tangent_chain = parse_bool_flag(value)?,
                    "chamfer_mode" => fb.chamfer_mode = value.clone(),
                    "chamfer_angle" | "chamfer_angle_deg" => fb.chamfer_angle_deg = value.clone(),
                    "variable_radius" => fb.variable_radius_enabled = parse_bool_flag(value)?,
                    "variable_radius_end" => fb.variable_radius_end = value.clone(),
                    "hole_standard" => fb.hole_standard = value.clone(),
                    "hole_kind" => fb.hole_kind = value.clone(),
                    "hole_size" => fb.hole_size = value.clone(),
                    "hole_fit" => fb.hole_fit = value.clone(),
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown feature builder parameter '{other}'"
                        )));
                    }
                }
                self.refresh_gizmo_handles();
                self.bump_sketch_revision();
                (
                    format!("Set feature builder {key} = {value}"),
                    json!({ "key": key, "value": value }),
                )
            }
            StudioAction::FeatureBuilderApply => {
                let fid = self.apply_feature_builder()?;
                (
                    format!("Applied feature #{}", fid.0),
                    json!({
                        "feature_id": fid.0,
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::FeatureBuilderClose => {
                self.close_feature_builder();
                (
                    "Closed feature builder".to_owned(),
                    json!({ "closed": true }),
                )
            }
            StudioAction::DocNew { workspace } => {
                let mode = parse_workspace_mode(workspace)?;
                self.create_new_document_for_mode(mode);
                (
                    format!("Created new {} document", mode.label()),
                    json!({
                        "workspace": mode.label(),
                        "doc_title": self.doc_title,
                    }),
                )
            }
            StudioAction::DocOpenSample { sample_id } => {
                self.open_sample(sample_id)?;
                (
                    format!("Opened sample '{sample_id}'"),
                    json!({
                        "sample_id": sample_id,
                        "doc_title": self.doc_title,
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::DocUndo => {
                let undone = self.undo()?;
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                let undo_depth = self.history.undo_stack.undo_len();
                let redo_depth = self.history.undo_stack.redo_len();
                (
                    if undone {
                        "Undid last edit".to_owned()
                    } else {
                        "Nothing to undo".to_owned()
                    },
                    json!({
                        "undone": undone,
                        "undo_remaining": undo_depth,
                        "redo_remaining": redo_depth,
                        "undo_depth": undo_depth,
                        "redo_depth": redo_depth,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::DocRedo => {
                let redone = self.redo()?;
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                let undo_depth = self.history.undo_stack.undo_len();
                let redo_depth = self.history.undo_stack.redo_len();
                (
                    if redone {
                        "Redid edit".to_owned()
                    } else {
                        "Nothing to redo".to_owned()
                    },
                    json!({
                        "redone": redone,
                        "undo_remaining": undo_depth,
                        "redo_remaining": redo_depth,
                        "undo_depth": undo_depth,
                        "redo_depth": redo_depth,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::DocReset => {
                self.create_new_document_for_mode(WorkspaceMode::Part);
                self.doc_title = "untitled.calibr".to_owned();
                self.toast = Some((false, "Reset document to blank state".to_owned()));
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                (
                    "Reset document to blank state".to_owned(),
                    json!({
                        "approved": true,
                        "reset": true,
                        "doc_title": self.doc_title,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::DocApplyCst { cst_source } => {
                let changed = self.sync_document_from_assistant_cst(cst_source)?;
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                (
                    if changed {
                        format!(
                            "Applied CST document ({} bodies, {} features)",
                            self.bodies.len(),
                            self.features.len()
                        )
                    } else {
                        "CST document unchanged".to_owned()
                    },
                    json!({
                        "changed": changed,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::ParamSet { name, value } => {
                self.apply_param_edit(name, value)?;
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                (
                    format!("Set parameter {name} = {value}"),
                    json!({
                        "name": name,
                        "value": value,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::ParamRemove { name } => {
                self.remove_param(name)?;
                let rev = self.geometry_revision;
                (
                    format!("Removed parameter {name}"),
                    json!({
                        "name": name,
                        "revision": rev,
                        "param_count": self.params.len(),
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                    }),
                )
            }
            StudioAction::DesignTableOpen => {
                self.design_table_modal.open = true;
                self.design_table_modal.selected_config_id = self.active_config_id.map(|id| id.0);
                (
                    "Opened Design Table".to_owned(),
                    json!({
                        "open": true,
                        "config_count": self.configs.len(),
                        "active_config": self.active_config,
                    }),
                )
            }
            StudioAction::DesignTableUpsertConfig {
                name,
                param_overrides,
                material,
                part_number,
                activate,
            } => {
                self.ensure_history_seeded();
                let trimmed = name.trim();
                let mut cfg = self
                    .history
                    .doc
                    .configs()
                    .into_iter()
                    .find(|decl| decl.name.eq_ignore_ascii_case(trimmed))
                    .map(calibr::model::Configuration::from)
                    .unwrap_or_else(|| {
                        let next_id = self
                            .history
                            .doc
                            .configs()
                            .into_iter()
                            .map(|c| c.id.0)
                            .max()
                            .unwrap_or(0)
                            .saturating_add(1);
                        calibr::model::Configuration::new(calibr::model::ConfigId(next_id), trimmed)
                    });
                for (k, v) in param_overrides {
                    if v.trim().is_empty() {
                        cfg.param_overrides.remove(k);
                    } else {
                        let resolved =
                            crate::document::resolve_param_expr_with_unit(&self.history.doc, k, v)?;
                        cfg.param_overrides.insert(k.clone(), resolved);
                    }
                }
                if let Some(mat) = material {
                    let m = mat.trim();
                    cfg.material = (!m.is_empty()).then(|| m.to_owned());
                }
                if let Some(pn) = part_number {
                    let p = pn.trim();
                    cfg.part_number = (!p.is_empty()).then(|| p.to_owned());
                }
                let cid = self.upsert_design_table_config(cfg, *activate)?;
                (
                    format!("Updated Design Table config '{trimmed}'"),
                    json!({
                        "config_id": cid.0,
                        "active_config": self.active_config,
                        "config_count": self.configs.len(),
                    }),
                )
            }
            StudioAction::ViewStandard { view } => {
                let sv = parse_standard_view(view)?;
                self.snap_view(sv);
                (
                    format!("Snapped view to {sv:?}"),
                    json!({ "view": format!("{sv:?}") }),
                )
            }
            StudioAction::ViewFit => {
                self.fit_all()?;
                (
                    "Fitted all bodies to viewport".to_owned(),
                    json!({ "fitted": true }),
                )
            }
            StudioAction::ViewShading { mode } => {
                let sm = parse_shading_mode(mode)?;
                self.set_shading_mode(sm);
                (
                    format!("Set shading mode to {sm:?}"),
                    json!({ "shading": format!("{sm:?}") }),
                )
            }
            StudioAction::ViewProjectionToggle => {
                self.toggle_projection();
                (
                    format!("Projection toggled to {:?}", self.scene.camera.projection),
                    json!({ "projection": format!("{:?}", self.scene.camera.projection) }),
                )
            }
            StudioAction::ViewCamera { eye, target } => {
                if !eye.iter().chain(target.iter()).all(|v| v.is_finite()) {
                    return Err(AppError::Cli(
                        "ViewCamera eye and target coordinates must be finite".to_owned(),
                    ));
                }
                let dir = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
                let dist = norm3(dir);
                if !dist.is_finite() || dist <= 1e-9 {
                    return Err(AppError::Cli(
                        "ViewCamera eye and target must not coincide".to_owned(),
                    ));
                }
                let f = [dir[0] / dist, dir[1] / dist, dir[2] / dist];
                let candidate_ups = [
                    self.scene.camera.up,
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                ];
                let up = candidate_ups
                    .into_iter()
                    .find(|u| norm3(cross3(f, *u)) > 1e-6)
                    .unwrap_or([0.0, 1.0, 0.0]);
                let prev_cam = self.scene.camera;
                self.scene.camera.eye = *eye;
                self.scene.camera.target = *target;
                self.scene.camera.up = up;
                if let Err(err) = self.scene.camera.validate() {
                    self.scene.camera = prev_cam;
                    return Err(err.into());
                }
                self.bump_scene_revision();
                (
                    format!("Camera set to eye={eye:?} target={target:?}"),
                    json!({ "eye": eye, "target": target }),
                )
            }
            StudioAction::ViewFocusBody { body_id } => {
                let body = self.scene.bodies.get(&BodyId(*body_id)).ok_or_else(|| {
                    AppError::Cli(format!("body_id {body_id} not found in scene"))
                })?;
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                let mut any = false;
                for &p in &body.mesh.welded_positions {
                    any = true;
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(p[k]);
                        bmax[k] = bmax[k].max(p[k]);
                    }
                }
                if any && bmin[0].is_finite() && bmax[0].is_finite() {
                    let aspect = f64::from(self.viewport_size.0.max(1))
                        / f64::from(self.viewport_size.1.max(1));
                    self.scene.camera.fit_bounds(bmin, bmax, aspect);
                    self.bump_scene_revision();
                }
                (
                    format!("Focused camera on body {body_id}"),
                    json!({
                        "focused_body_id": body_id,
                        "eye": self.scene.camera.eye,
                        "target": self.scene.camera.target,
                    }),
                )
            }
            StudioAction::FeatureInsert {
                kind,
                name,
                body_id,
                params,
            } => {
                let norm_kind = kind.trim().to_ascii_lowercase();
                if !matches!(norm_kind.as_str(), "extrude" | "hole" | "fillet") {
                    return Err(AppError::Cli(format!(
                        "unsupported feature kind '{kind}'; expected extrude, hole, or fillet"
                    )));
                }
                let next_id = self
                    .history
                    .doc
                    .features()
                    .into_iter()
                    .map(|f| f.id.0)
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1);
                let default_body =
                    (*body_id).or_else(|| self.history.doc.bodies().first().map(|b| b.id.0));
                let mut ops = Vec::new();
                if let Some(bid) = default_body
                    && !self.history.doc.bodies().iter().any(|b| b.id.0 == bid)
                {
                    ops.push(PatchOp::UpsertBody {
                        id: BodyId(bid),
                        name: format!("Body_{bid}"),
                    });
                }
                let decl = FeatureDecl::new(FeatureId(next_id), norm_kind.clone(), name.clone())
                    .with_body(default_body.map(BodyId))
                    .with_params(params.clone());
                ops.push(PatchOp::InsertFeature {
                    before: self.insert_before_feature(),
                    feature: Box::new(decl),
                });
                self.apply_cst_patch(CstPatch::new(ops), format!("Insert {norm_kind} `{name}`"))?;
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                (
                    format!("Inserted {norm_kind} feature `{name}`"),
                    json!({
                        "kind": norm_kind,
                        "name": name,
                        "feature_id": next_id,
                        "body_id": default_body,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::MaterialAssign { preset, body_id } => {
                let trimmed = preset.trim();
                let (display_name, appearance, density_kg_m3, canonical_id) =
                    if let Some((disp, app)) =
                        crate::render_studio::resolve_render_material_appearance(trimmed)
                    {
                        let reg = MaterialRegistry::with_builtin_presets();
                        let solid = reg
                            .solid_by_str(trimmed)
                            .or_else(|| reg.solid_by_str(&trimmed.replace('-', "_")));
                        let density = solid.map_or(2700.0, |m| m.density_kg_m3);
                        let cid =
                            solid.map_or_else(|| trimmed.to_owned(), |m| m.id.as_str().to_owned());
                        (disp, app, density, cid)
                    } else {
                        return Err(AppError::Cli(format!("unknown material preset '{preset}'")));
                    };
                let mat = crate::render_studio::display_material_from_matlr(&appearance);
                let swatch = [
                    (mat.base_rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (mat.base_rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    (mat.base_rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                ];
                if let Some(bid) = *body_id {
                    if let Some(body) = self.scene.bodies.get_mut(&BodyId(bid)) {
                        body.material = mat;
                    }
                    if let Some(row) = self.bodies.iter_mut().find(|r| r.id == bid) {
                        row.color_hex = swatch;
                    }
                    if let Some(eval_arc) = self.last_eval.as_mut() {
                        let eval = Arc::make_mut(eval_arc);
                        if let Some(body) = eval.bodies.get_mut(&BodyId(bid)) {
                            body.mass.mass = body.mass.volume * 1e-9 * density_kg_m3;
                        }
                        let total_mass: f64 = eval.bodies.values().map(|b| b.mass.mass).sum();
                        if let Some(combined) = eval.combined_mass.as_mut() {
                            combined.mass = total_mass;
                        }
                    }
                } else {
                    for (&bid, body) in &mut self.scene.bodies {
                        body.material = mat;
                        if let Some(row) = self.bodies.iter_mut().find(|r| r.id == bid.0) {
                            row.color_hex = swatch;
                        }
                    }
                }
                self.render_studio.active_material_slug = canonical_id.clone();
                self.toast = Some((false, format!("Assigned material {display_name}")));
                self.bump_scene_revision();
                let rev = self.geometry_revision;
                let rev_tag = format!("rev-{rev}");
                (
                    format!("Assigned material {display_name}"),
                    json!({
                        "preset": canonical_id,
                        "body_id": body_id,
                        "density_kg_m3": density_kg_m3,
                        "revision": rev,
                        "revision_tag": rev_tag,
                        "undo_depth": self.history.undo_stack.undo_len(),
                        "redo_depth": self.history.undo_stack.redo_len(),
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::HubOpen => {
                self.open_start_hub();
                (
                    "Opened Start Hub".to_owned(),
                    json!({ "show_start_hub": self.show_start_hub }),
                )
            }
            StudioAction::HubDismiss => {
                self.dismiss_start_hub();
                (
                    "Dismissed Start Hub".to_owned(),
                    json!({ "show_start_hub": self.show_start_hub }),
                )
            }
            StudioAction::ThemeToggle => {
                self.toggle_theme();
                (
                    format!("Theme toggled to {:?}", self.theme),
                    json!({ "theme": format!("{:?}", self.theme) }),
                )
            }
            StudioAction::ZenToggle => {
                self.toggle_zen_mode();
                (
                    format!("Zen mode: {}", self.zen_mode),
                    json!({ "zen_mode": self.zen_mode }),
                )
            }
            StudioAction::CopilotToggle => {
                self.toggle_copilot();
                (
                    format!("Assistant open: {}", self.copilot.open),
                    json!({ "assistant_open": self.copilot.open }),
                )
            }
            StudioAction::PaletteToggle => {
                self.toggle_command_palette();
                (
                    format!("Command palette open: {}", self.command_palette.is_some()),
                    json!({ "palette_open": self.command_palette.is_some() }),
                )
            }
            StudioAction::InspectorClose => {
                if self.inspector == InspectorPanel::ExplodedView {
                    self.close_explode_panel();
                } else if matches!(self.inspector, InspectorPanel::FeatureBuilder(_)) {
                    self.close_feature_builder();
                } else {
                    self.inspector = InspectorPanel::Hidden;
                    self.text_input_focused = false;
                }
                self.inspector_dismissed = true;
                (
                    "Closed inspector panel".to_owned(),
                    json!({ "inspector_open": self.has_docked_inspector() }),
                )
            }
            StudioAction::DraftingCommand { command } => {
                let canonical = self.dispatch_drafting_command(command)?;
                (
                    format!("Executed drafting command: {canonical}"),
                    json!({ "command": canonical }),
                )
            }
            StudioAction::SidebarSelectFeature { feature_id } => {
                let label = self
                    .features
                    .iter()
                    .find(|f| f.id == *feature_id)
                    .map(|f| f.label.clone())
                    .ok_or_else(|| {
                        AppError::Cli(format!("feature #{feature_id} not found in sidebar"))
                    })?;
                for row in &mut self.features {
                    row.is_selected = row.id == *feature_id;
                }
                self.selection_label = format!("Feature: {label}");
                self.bump_scene_revision();
                (
                    format!("Selected feature #{feature_id} ({label})"),
                    json!({ "feature_id": feature_id, "label": label }),
                )
            }
            StudioAction::SidebarToggleBodyVisibility { body_id } => {
                let bid = BodyId(*body_id);
                let mut found = false;
                let mut next_visible = true;
                if let Some(row) = self.bodies.iter_mut().find(|r| r.id == *body_id) {
                    row.visible = !row.visible;
                    next_visible = row.visible;
                    found = true;
                }
                if let Some(sb) = self.scene.bodies.get_mut(&bid) {
                    if found {
                        sb.visible = next_visible;
                    } else {
                        sb.visible = !sb.visible;
                        next_visible = sb.visible;
                        found = true;
                    }
                }
                if !found {
                    return Err(AppError::Cli(format!("body #{body_id} not found")));
                }
                self.bump_scene_revision();
                (
                    format!("Body #{body_id} visibility: {next_visible}"),
                    json!({ "body_id": body_id, "visible": next_visible }),
                )
            }
            StudioAction::SidebarSetRollback { feature_id } => {
                let target = feature_id.map(FeatureId);
                self.set_rollback_cursor(target)?;
                (
                    match feature_id {
                        Some(fid) => format!("Rolled back to feature #{fid}"),
                        None => "Cleared feature rollback cursor".to_owned(),
                    },
                    json!({
                        "feature_id": feature_id,
                        "rollback_index": self.rollback_index,
                    }),
                )
            }
            StudioAction::SidebarRenameFeature { feature_id, name } => {
                self.rename_feature(FeatureId(*feature_id), name)?;
                (
                    format!("Renamed feature #{feature_id} to '{name}'"),
                    json!({ "feature_id": feature_id, "name": name }),
                )
            }
            StudioAction::SidebarSetFeatureSuppressed {
                feature_id,
                suppressed,
                cascade,
            } => {
                self.set_feature_suppressed(FeatureId(*feature_id), *suppressed, *cascade)?;
                (
                    format!("Feature #{feature_id} suppressed={suppressed}"),
                    json!({
                        "feature_id": feature_id,
                        "suppressed": suppressed,
                        "cascade_dialog": self.cascade_dialog.is_some(),
                    }),
                )
            }
            StudioAction::SidebarMoveFeatureBefore {
                feature_id,
                before_feature_id,
            } => {
                self.move_feature_before(FeatureId(*feature_id), before_feature_id.map(FeatureId))?;
                (
                    format!("Moved feature #{feature_id} before {before_feature_id:?}"),
                    json!({ "feature_id": feature_id, "before_feature_id": before_feature_id }),
                )
            }
            StudioAction::SidebarSuppressBlockedDependents => {
                self.suppress_blocked_dependents()?;
                (
                    "Suppressed blocked downstream dependents".to_owned(),
                    json!({ "cascade_dialog": self.cascade_dialog.is_some() }),
                )
            }
            StudioAction::SidebarToggleFeatureExpanded { feature_id } => {
                self.toggle_feature_expanded(*feature_id);
                let collapsed = self.collapsed_features.contains(feature_id);
                (
                    format!("Feature #{feature_id} expanded: {}", !collapsed),
                    json!({ "feature_id": feature_id, "expanded": !collapsed }),
                )
            }
            StudioAction::SidebarToggleBodyExpanded { body_id } => {
                self.toggle_body_expanded(*body_id);
                let collapsed = self.collapsed_bodies.contains(body_id);
                (
                    format!("Body #{body_id} expanded: {}", !collapsed),
                    json!({ "body_id": body_id, "expanded": !collapsed }),
                )
            }
            StudioAction::SidebarIsolateBody { body_id } => {
                match body_id {
                    Some(id) => {
                        self.toggle_isolate_body(BodyId(*id));
                    }
                    None => {
                        if let Some(current) = self.isolated_body {
                            self.toggle_isolate_body(current);
                        }
                    }
                }
                let isolated = self.isolated_body.map(|b| b.0);
                (
                    match isolated {
                        Some(id) => format!("Isolated body #{id}"),
                        None => "Exited body isolate mode".to_owned(),
                    },
                    json!({ "isolated_body": isolated }),
                )
            }
            StudioAction::SidebarApplyConfig { name } => {
                let applied = self.apply_config(name)?;
                (
                    format!("Applied configuration '{applied}'"),
                    json!({ "active_config": applied }),
                )
            }
            StudioAction::SidebarAppendMakerShape { shape } => {
                let kind = parse_maker_shape(shape)?;
                let fid = self.append_maker_shape(kind)?;
                (
                    format!("Appended Maker shape {}", kind.label()),
                    json!({ "shape": kind.label(), "feature_id": fid.0 }),
                )
            }
            StudioAction::SidebarMakerToggleHole => {
                let is_hole = self.toggle_active_body_hole_role()?;
                (
                    if is_hole {
                        "Active Maker body set to Hole".to_owned()
                    } else {
                        "Active Maker body set to Solid".to_owned()
                    },
                    json!({ "is_hole": is_hole }),
                )
            }
            StudioAction::SidebarMakerGroup => {
                let fid = self.group_maker_selection()?;
                (
                    format!("Grouped Maker selection (feature #{})", fid.0),
                    json!({ "feature_id": fid.0 }),
                )
            }
            StudioAction::SidebarMakerAlign => {
                let fid = self.align_maker_selection()?;
                (
                    format!("Aligned Maker selection (feature #{})", fid.0),
                    json!({ "feature_id": fid.0 }),
                )
            }
            StudioAction::SidebarMakerDropToWorkplane => {
                let fid = self.drop_to_workplane()?;
                (
                    format!("Dropped Maker body to workplane (feature #{})", fid.0),
                    json!({ "feature_id": fid.0 }),
                )
            }
            StudioAction::StatusToggleOsnap => {
                let enabled = self.toggle_osnap();
                (
                    format!("OSNAP {}", if enabled { "ON" } else { "OFF" }),
                    json!({ "osnap": enabled }),
                )
            }
            StudioAction::StatusToggleOrtho => {
                let enabled = self.toggle_ortho();
                (
                    format!("ORTHO {}", if enabled { "ON" } else { "OFF" }),
                    json!({ "ortho": enabled }),
                )
            }
            StudioAction::StatusCycleNavPreset => {
                let all = NavPreset::all();
                let idx = all.iter().position(|&p| p == self.nav_preset).unwrap_or(0);
                let next = all[(idx + 1) % all.len()];
                self.set_nav_preset(next);
                let preset = self.nav_preset.label();
                (
                    format!("Navigation preset: {preset}"),
                    json!({ "nav_preset": preset }),
                )
            }
            StudioAction::StatusCycleUiZoom => {
                let pct = self.cycle_ui_zoom_percent();
                (
                    format!("Interface size: {pct}%"),
                    json!({ "ui_zoom_percent": pct }),
                )
            }
            StudioAction::UiZoomSet { percent } => {
                let pct = self.set_ui_zoom_percent(*percent);
                (
                    format!("Interface size: {pct}%"),
                    json!({ "ui_zoom_percent": pct }),
                )
            }
            StudioAction::PaletteExecute { label } => {
                let msg = self.execute_palette_command(label)?;
                self.command_palette = None;
                (
                    format!("Executed palette command: {msg}"),
                    json!({ "label": label, "message": msg }),
                )
            }
            StudioAction::PaperSheetAdd => {
                let idx = self.add_paper_sheet();
                let sheet_name = self.active_sheet_name().to_owned();
                (
                    format!("Added paper sheet '{sheet_name}'"),
                    json!({
                        "sheet_count": self.paper_sheets.len(),
                        "active_sheet": idx,
                        "sheet_name": sheet_name,
                    }),
                )
            }
            StudioAction::PaperSheetSelect { index } => {
                if *index >= self.paper_sheets.len() {
                    return Err(AppError::Cli(format!(
                        "paper sheet index {index} out of bounds (count {})",
                        self.paper_sheets.len()
                    )));
                }
                self.select_paper_sheet(*index);
                let sheet_name = self.active_sheet_name().to_owned();
                (
                    format!("Selected paper sheet '{sheet_name}'"),
                    json!({
                        "sheet_count": self.paper_sheets.len(),
                        "active_sheet": self.active_sheet_index,
                        "sheet_name": sheet_name,
                    }),
                )
            }
            StudioAction::ExportExecute { format, path } => {
                let fmt = canonical_export_format(format)?;
                let out_path = self.confine_external_output_path(path, actor)?;
                let out_display = out_path.display().to_string();
                self.export_path = out_display.clone();
                let bytes = if fmt == "PDF/A-2b" {
                    if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                        let _ = self.evaluate_and_sync_scene()?;
                    }
                    crate::document::export_drawing_sheets_pdfa2b_to_path(
                        self.last_eval.as_deref(),
                        &self.assembly_components,
                        &self.assembly_instance_transforms,
                        &self.paper_sheets,
                        &self.doc_title,
                        &out_path,
                    )?
                } else {
                    export_scene_with_eval_and_meshes(
                        &self.scene,
                        self.last_eval.as_deref(),
                        &self.mesh_bodies,
                        &self.converted_brep_bodies,
                        fmt,
                        &self.unit_label,
                        &out_path,
                    )?
                };
                self.inspector = InspectorPanel::Hidden;
                self.toast = Some((false, format!("Exported {fmt} ({bytes} B) → {out_display}")));
                (
                    format!("Exported {fmt} ({bytes} B)"),
                    json!({
                        "format": fmt,
                        "exported_path": out_display,
                        "bytes_written": bytes,
                    }),
                )
            }
            StudioAction::TutorialStart { tutorial_id } => {
                if !self.start_tutorial(tutorial_id) {
                    return Err(AppError::Cli(format!("unknown tutorial '{tutorial_id}'")));
                }
                let step = self.active_tutorial.as_ref().map_or(0, |t| t.current_step);
                let total = self.active_tutorial.as_ref().map_or(0, |t| t.steps.len());
                (
                    format!("Started tutorial '{tutorial_id}'"),
                    json!({
                        "tutorial_id": tutorial_id,
                        "tutorial_step": step,
                        "total_steps": total,
                    }),
                )
            }
            StudioAction::TutorialAdvance => {
                let active = self.advance_tutorial_step();
                let step = self.active_tutorial.as_ref().map(|t| t.current_step);
                (
                    if active {
                        "Advanced tutorial to next step".to_owned()
                    } else {
                        "Completed or dismissed tutorial".to_owned()
                    },
                    json!({
                        "active": active,
                        "tutorial_step": step,
                    }),
                )
            }
            StudioAction::TutorialDismiss => {
                self.active_tutorial = None;
                (
                    "Dismissed tutorial HUD".to_owned(),
                    json!({ "active": false }),
                )
            }
            StudioAction::TutorialShowMe => {
                let step_title = self
                    .active_tutorial
                    .as_ref()
                    .and_then(crate::state::OnboardingTutorial::current_step_ref)
                    .map(|s| s.title.clone())
                    .unwrap_or_default();
                self.run_tutorial_show_me().map_err(AppError::Cli)?;
                let step = self.active_tutorial.as_ref().map(|t| t.current_step);
                (
                    format!("Executed tutorial Show Me for '{step_title}'"),
                    json!({
                        "executed": true,
                        "step_title": step_title,
                        "tutorial_step": step,
                        "active": self.active_tutorial.is_some(),
                    }),
                )
            }
            StudioAction::AssistantSetTab { tab } => {
                let parsed = parse_copilot_tab(tab)?;
                self.copilot.active_tab = parsed;
                (
                    format!("Assistant tab set to {parsed:?}"),
                    json!({ "tab": format!("{parsed:?}") }),
                )
            }
            StudioAction::AssistantRunPlaybook { playbook } => {
                let kind = parse_copilot_playbook(playbook)?;
                let report = self.copilot_run_playbook(kind)?;
                (
                    format!("Ran playbook '{}'", kind.title()),
                    json!({
                        "playbook": kind.title(),
                        "playbook_report": report,
                    }),
                )
            }
            StudioAction::AssistantNewThread => {
                self.assistant_new_thread();
                (
                    "Started new Assistant thread".to_owned(),
                    json!({ "message_count": self.copilot.messages.len() }),
                )
            }
            StudioAction::AssistantApprovePendingPatch => {
                let applied = self.copilot_approve_pending_patch()?;
                (
                    if applied {
                        "Approved and applied pending Assistant patch".to_owned()
                    } else {
                        "No pending Assistant patch to approve".to_owned()
                    },
                    json!({ "applied": applied }),
                )
            }
            StudioAction::AssistantDiscardPendingPatch => {
                self.copilot_discard_pending_patch();
                (
                    "Discarded pending Assistant patch".to_owned(),
                    json!({ "has_pending_patch": self.copilot.pending_patch.is_some() }),
                )
            }
            StudioAction::AssistantRepreviewPendingPatch => {
                self.copilot_repreview_pending_patch()?;
                (
                    "Re-previewed pending Assistant patch".to_owned(),
                    json!({ "has_pending_patch": self.copilot.pending_patch.is_some() }),
                )
            }
            StudioAction::DirectEditApply => {
                let (op_name, committed_drag) = self.apply_pending_direct_edit()?;
                (
                    format!("Applied direct edit '{op_name}'"),
                    json!({
                        "applied": true,
                        "committed_gizmo_drag": committed_drag,
                        "op_name": op_name,
                    }),
                )
            }
            StudioAction::SurfaceKnitApply { tolerance_mm } => {
                let tol = tolerance_mm.unwrap_or_else(|| match self.inspector {
                    InspectorPanel::SurfaceKnit { tolerance_mm, .. } => tolerance_mm,
                    _ => 0.01,
                });
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(AppError::Render(
                        "surface knit tolerance_mm must be finite and positive".to_owned(),
                    ));
                }
                let fid = self.surface_knit(tol)?;
                (
                    format!(
                        "Knitted surface to solid (feature {}, tol {tol:.4} mm)",
                        fid.0
                    ),
                    json!({
                        "feature_id": fid.0,
                        "tolerance_mm": tol,
                        "body_count": self.scene.bodies.len(),
                    }),
                )
            }
            StudioAction::SurfaceThickenApply { thickness_mm } => {
                let thickness = thickness_mm.unwrap_or_else(|| match self.inspector {
                    InspectorPanel::SurfaceKnit { thicken_mm, .. } => thicken_mm,
                    _ => 2.0,
                });
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(AppError::Render(
                        "surface thicken thickness_mm must be finite and positive".to_owned(),
                    ));
                }
                let fid = self.surface_thicken(thickness)?;
                (
                    format!("Thickened surface by {thickness:.2} mm (feature {})", fid.0),
                    json!({
                        "feature_id": fid.0,
                        "thickness_mm": thickness,
                        "body_count": self.scene.bodies.len(),
                    }),
                )
            }
            StudioAction::MoldSetPullDir { dir } => {
                if !dir.iter().all(|v| v.is_finite()) || norm3(*dir) <= 1.0e-9 {
                    return Err(AppError::Render(
                        "mold pull direction must be finite and non-zero".to_owned(),
                    ));
                }
                let dir_f32 = [dir[0] as f32, dir[1] as f32, dir[2] as f32];
                let report = self.set_mold_pull_direction(dir_f32)?;
                (
                    format!(
                        "Updated mold pull direction to [{:.2}, {:.2}, {:.2}]",
                        dir[0], dir[1], dir[2]
                    ),
                    json!({
                        "pull_dir": dir,
                        "tooling_ready": report.tooling_ready,
                        "core_area_mm2": report.core_area_mm2,
                        "cavity_area_mm2": report.cavity_area_mm2,
                        "marginal_draft_area_mm2": report.marginal_draft_area_mm2,
                        "undercut_area_mm2": report.undercut_area_mm2,
                        "parting_loop_count": report.parting_lines.len(),
                    }),
                )
            }
            StudioAction::MoldSetMinDraftDeg { deg } => {
                if !deg.is_finite() || *deg <= 0.0 {
                    return Err(AppError::Render(
                        "mold min_draft_deg must be finite and positive".to_owned(),
                    ));
                }
                let report = self.set_mold_min_draft_deg(*deg as f32)?;
                (
                    format!(
                        "Updated mold min draft angle to {:.1}°",
                        self.scene.min_draft_deg
                    ),
                    json!({
                        "min_draft_deg": self.scene.min_draft_deg,
                        "tooling_ready": report.tooling_ready,
                        "core_area_mm2": report.core_area_mm2,
                        "cavity_area_mm2": report.cavity_area_mm2,
                        "marginal_draft_area_mm2": report.marginal_draft_area_mm2,
                        "undercut_area_mm2": report.undercut_area_mm2,
                        "parting_loop_count": report.parting_lines.len(),
                    }),
                )
            }
            StudioAction::ExplodeAuto => {
                self.auto_explode_assembly();
                let _ = self.fit_all();
                let exploded_pct = (self.explode_factor * 100.0).round();
                (
                    format!(
                        "Auto-exploded assembly ({} steps, {exploded_pct:.0}%)",
                        self.explode_steps.len()
                    ),
                    json!({
                        "step_count": self.explode_steps.len(),
                        "explode_factor": self.explode_factor,
                        "exploded_pct": exploded_pct,
                    }),
                )
            }
            StudioAction::ExplodeCollapse => {
                self.collapse_exploded_view();
                let exploded_pct = (self.explode_factor * 100.0).round();
                (
                    "Collapsed exploded view".to_owned(),
                    json!({
                        "step_count": self.explode_steps.len(),
                        "explode_factor": self.explode_factor,
                        "exploded_pct": exploded_pct,
                    }),
                )
            }
            StudioAction::ExplodeSetFactor { factor } => {
                if !factor.is_finite() {
                    return Err(AppError::Render("explode factor must be finite".to_owned()));
                }
                let clamped = factor.clamp(0.0, 1.0);
                self.set_explode_factor(clamped);
                let exploded_pct = (self.explode_factor * 100.0).round();
                (
                    format!("Set explode factor to {exploded_pct:.0}%"),
                    json!({
                        "step_count": self.explode_steps.len(),
                        "explode_factor": self.explode_factor,
                        "exploded_pct": exploded_pct,
                    }),
                )
            }
            StudioAction::SimApplyMaterial { slug } => self.action_sim_apply_material(slug)?,
            StudioAction::SimGenerateMesh => self.action_sim_generate_mesh()?,
            StudioAction::SimRunFea => {
                let out = self.action_sim_run_fea()?;
                self.sim_setup.selected_node = SimBrowserSelection::Results;
                self.sim_setup.active_tab = SimSetupTab::Results;
                out
            }
            StudioAction::DesignStudyRefresh => self.action_design_study_refresh()?,
            StudioAction::DesignStudyRun => self.action_design_study_run()?,
            StudioAction::DesignStudyCancel => self.action_design_study_cancel()?,
            StudioAction::ErgoRecompute => self.action_ergo_recompute()?,
            StudioAction::ErgoSetPosture { posture } => self.action_ergo_set_posture(posture)?,
            StudioAction::PrintPreflightRecompute => self.action_print_preflight_recompute()?,
            StudioAction::PrintPreflightClearHighlights => {
                self.action_print_preflight_clear_highlights()?
            }
            StudioAction::RenderStudioSetQuality { preset } => {
                self.action_render_studio_set_quality(preset)?
            }
            StudioAction::RenderStudioRun { output_path } => {
                self.action_render_studio_run(output_path.as_deref(), actor)?
            }
            StudioAction::RenderStudioCancel => self.action_render_studio_cancel()?,
            StudioAction::DocSave { path } => self.action_doc_save(path, actor)?,
            StudioAction::DocOpen { path } => self.action_doc_open(path, actor)?,
            StudioAction::SelectBody { body_id, append } => {
                self.action_select_body(*body_id, *append)?
            }
            StudioAction::SelectFace {
                body_id,
                face_index,
                append,
            } => self.action_select_face(*body_id, *face_index, *append)?,
            StudioAction::SelectEdge {
                body_id,
                edge_index,
                append,
            } => self.action_select_edge(*body_id, *edge_index, *append)?,
            StudioAction::ClearSelection => self.action_clear_selection()?,
            StudioAction::SimSetFixedSupport {
                face_set,
                body_id,
                face_index,
            } => {
                let out =
                    self.action_sim_set_fixed_support(face_set.as_deref(), *body_id, *face_index)?;
                if !self.sim_setup.supports.is_empty() {
                    let idx = self
                        .sim_setup
                        .active_support_idx
                        .min(self.sim_setup.supports.len() - 1);
                    self.sim_setup.active_support_idx = idx;
                    self.sim_setup.selected_node = SimBrowserSelection::Support(idx);
                    self.sim_setup.active_tab = SimSetupTab::Setup;
                }
                out
            }
            StudioAction::SimSetLoad {
                force_n,
                face_set,
                body_id,
                face_index,
            } => {
                let out =
                    self.action_sim_set_load(*force_n, face_set.as_deref(), *body_id, *face_index)?;
                if !self.sim_setup.loads.is_empty() {
                    let idx = self
                        .sim_setup
                        .active_load_idx
                        .min(self.sim_setup.loads.len() - 1);
                    self.sim_setup.active_load_idx = idx;
                    self.sim_setup.selected_node = SimBrowserSelection::Load(idx);
                    self.sim_setup.active_tab = SimSetupTab::Setup;
                }
                out
            }
            StudioAction::SketchStart {
                plane,
                offset_mm,
                body_id,
                face_index,
            } => self.action_sketch_start(plane.as_deref(), *offset_mm, *body_id, *face_index)?,
            StudioAction::SketchAddConstraint {
                kind,
                segment_a,
                segment_b,
                point_a,
                point_b,
                value_mm,
            } => self.action_sketch_add_constraint(
                kind,
                *segment_a,
                *segment_b,
                point_a.as_ref(),
                point_b.as_ref(),
                *value_mm,
            )?,
            StudioAction::SketchTrim { segment_id, pick } => {
                self.action_sketch_trim(*segment_id, *pick)?
            }
            StudioAction::SketchOffset {
                segment_ids,
                distance_mm,
            } => self.action_sketch_offset(segment_ids, *distance_mm)?,
            StudioAction::SketchFillet {
                seg_a,
                seg_b,
                radius_mm,
            } => self.action_sketch_fillet(*seg_a, *seg_b, *radius_mm)?,
            StudioAction::SketchRegionBoolean { op } => self.action_sketch_region_boolean(op)?,
            StudioAction::SketchFinish { discard } => self.action_sketch_finish(*discard)?,
            StudioAction::AssemblyInsert => self.action_assembly_insert()?,
            StudioAction::AssemblyAddMate {
                part_a,
                part_b,
                mate_kind,
                offset_mm,
            } => self.action_assembly_add_mate(
                part_a.as_deref(),
                part_b.as_deref(),
                mate_kind.as_deref(),
                *offset_mm,
            )?,
            StudioAction::AssemblyCheckInterference => self.action_assembly_check_interference()?,
            StudioAction::AssemblyStepJoint {
                joint_id,
                target_value,
            } => self.action_assembly_step_joint(*joint_id, *target_value)?,
            StudioAction::DrawingGenerate {
                include_section,
                include_dims,
                show_title_block,
                export_format,
                export_path,
            } => self.action_drawing_generate(
                *include_section,
                *include_dims,
                *show_title_block,
                export_format.as_deref(),
                export_path.as_deref(),
                actor,
            )?,
            StudioAction::CamGenerate {
                tool_diameter_mm,
                stepdown_mm,
                feed_mm_min,
                output_path,
            } => self.action_cam_generate(
                *tool_diameter_mm,
                *stepdown_mm,
                *feed_mm_min,
                output_path.as_deref(),
                actor,
            )?,
            StudioAction::SimRunCfd {
                mode,
                inlet_velocity_m_s,
                fluid,
            } => self.action_sim_run_cfd(mode.as_deref(), *inlet_velocity_m_s, fluid.as_deref())?,
            StudioAction::SimRunMbd {
                duration_s,
                gravity_m_s2,
            } => self.action_sim_run_mbd(*duration_s, *gravity_m_s2)?,
            StudioAction::SimOpenSetup => self.action_sim_open_setup()?,
            StudioAction::SimSetElementOrder { order } => {
                self.action_sim_set_element_order(order)?
            }
            StudioAction::SimSetStudyKind { kind } => self.action_sim_set_study_kind(kind)?,
            StudioAction::SimSetPlotMode { mode } => self.action_sim_set_plot_mode(mode)?,
            StudioAction::SimAddSupport {
                kind,
                face_set,
                body_id,
                face_index,
                name,
                patch_kind,
                center_mm,
                diameter_mm,
                width_mm,
                height_mm,
                tangent_u,
                normal,
                radial_fixed,
                axial_fixed,
                tangential_fixed,
                axis_origin_mm,
                axis_dir,
                fix_xyz,
                disp_mm,
                k_n_n_mm3,
                k_t_n_mm3,
            } => {
                let sup_kind = match kind
                    .as_deref()
                    .unwrap_or("fixed")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "fixed" => SimSupportKind::Fixed,
                    "roller" => SimSupportKind::Roller,
                    "pin" => SimSupportKind::Pin,
                    "prescribed_displacement" => SimSupportKind::PrescribedDisplacement,
                    "symmetry" => SimSupportKind::Symmetry,
                    "elastic_winkler" => SimSupportKind::ElasticWinkler,
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown support kind '{other}'; expected fixed, roller, pin, prescribed_displacement, symmetry, or elastic_winkler"
                        )));
                    }
                };
                let target = resolve_axp_sim_target(
                    self,
                    face_set.as_deref(),
                    *body_id,
                    *face_index,
                    patch_kind.as_deref(),
                    *center_mm,
                    *diameter_mm,
                    *width_mm,
                    *height_mm,
                    *tangent_u,
                    None,
                    false,
                    true,
                )?;
                self.sim_setup.reconcile_legacy_sync();
                let id = self.sim_setup.next_support_id();
                let item_name = name
                    .clone()
                    .unwrap_or_else(|| format!("{} {id}", sup_kind.label()));
                let defaults = SimSupportItem::default();
                self.sim_setup.supports.push(SimSupportItem {
                    id,
                    name: item_name.clone(),
                    enabled: true,
                    kind: sup_kind,
                    target,
                    normal: *normal,
                    radial_fixed: radial_fixed.unwrap_or(defaults.radial_fixed),
                    axial_fixed: axial_fixed.unwrap_or(defaults.axial_fixed),
                    tangential_fixed: tangential_fixed.unwrap_or(defaults.tangential_fixed),
                    axis_origin_mm: axis_origin_mm.unwrap_or(defaults.axis_origin_mm),
                    axis_dir: axis_dir.unwrap_or(defaults.axis_dir),
                    fix_xyz: fix_xyz.unwrap_or(defaults.fix_xyz),
                    disp_mm: disp_mm.unwrap_or(defaults.disp_mm),
                    csys: defaults.csys,
                    k_n_n_mm3: k_n_n_mm3.unwrap_or(defaults.k_n_n_mm3),
                    k_t_n_mm3: k_t_n_mm3.unwrap_or(defaults.k_t_n_mm3),
                });
                let idx = self.sim_setup.supports.len() - 1;
                self.sim_setup.active_support_idx = idx;
                self.sim_setup.supports_section_open = true;
                self.sim_setup.expanded_support_id = Some(id);
                self.sim_setup.expanded_load_id = None;
                self.sim_setup.sync_items_to_legacy();
                self.inspector = InspectorPanel::SimSetup;
                self.update_sim_overlay_arrows();
                self.bump_sketch_revision();
                (
                    format!("Added {} support '{item_name}'", sup_kind.label()),
                    json!({
                        "id": id,
                        "index": idx,
                        "count": self.sim_setup.supports.len(),
                        "kind": sup_kind.slug(),
                    }),
                )
            }
            StudioAction::SimRemoveSupport { index, id } => {
                self.action_sim_remove_support(*index, *id)?
            }
            StudioAction::SimSelectSupport { index } => self.action_sim_select_support(*index)?,
            StudioAction::SimAddLoad {
                kind,
                face_set,
                body_id,
                face_index,
                name,
                patch_kind,
                center_mm,
                diameter_mm,
                width_mm,
                height_mm,
                tangent_u,
                point_mm,
                force_n,
                pressure_mpa,
                torque_nm,
                ref_point_mm,
                axis_dir,
                moment_nm,
                gravity_m_s2,
                fluid_density_kg_m3,
                compressive_only,
                bearing_load_dir,
                bearing_total_force_n,
                omega_rad_s,
                alpha_rad_s2,
                coupling,
            } => {
                let load_kind = match kind
                    .as_deref()
                    .unwrap_or("distributed_force")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "distributed_force" | "distributed" => SimLoadKind::DistributedForce,
                    "pressure" => SimLoadKind::Pressure,
                    "point_force" | "point" => SimLoadKind::PointForce,
                    "torque" => SimLoadKind::Torque,
                    "hydrostatic" => SimLoadKind::Hydrostatic,
                    "bearing" => SimLoadKind::Bearing,
                    "remote_force" | "remote" => SimLoadKind::RemoteForce,
                    "gravity" => SimLoadKind::Gravity,
                    "centrifugal" => SimLoadKind::Centrifugal,
                    other => {
                        return Err(AppError::Cli(format!("unknown load kind '{other}'")));
                    }
                };
                let is_body_load =
                    matches!(load_kind, SimLoadKind::Gravity | SimLoadKind::Centrifugal);
                let target = resolve_axp_sim_target(
                    self,
                    face_set.as_deref(),
                    *body_id,
                    *face_index,
                    patch_kind.as_deref(),
                    *center_mm,
                    *diameter_mm,
                    *width_mm,
                    *height_mm,
                    *tangent_u,
                    *point_mm,
                    is_body_load,
                    true,
                )?;
                self.sim_setup.reconcile_legacy_sync();
                let id = self.sim_setup.next_load_id();
                let item_name = name
                    .clone()
                    .unwrap_or_else(|| format!("{} {id}", load_kind.label()));
                let defaults = SimLoadItem::default();
                let f = force_n.unwrap_or(defaults.force_n);
                let dir = SimLoadDirection::from_force_vector(f);
                let torque_coupling = match coupling
                    .as_deref()
                    .map(|c| c.trim().to_ascii_lowercase())
                    .as_deref()
                {
                    Some("rigid_rbe2") => TorqueCoupling::RigidRbe2,
                    Some("distributing_rbe3" | "deformable_rbe3") => {
                        TorqueCoupling::DistributingRbe3
                    }
                    _ => defaults.torque_coupling,
                };
                let remote_coupling = match coupling
                    .as_deref()
                    .map(|c| c.trim().to_ascii_lowercase())
                    .as_deref()
                {
                    Some("rigid_rbe2") => RemoteCoupling::RigidRbe2,
                    _ => RemoteCoupling::DeformableRbe3,
                };
                self.sim_setup.loads.push(SimLoadItem {
                    id,
                    name: item_name.clone(),
                    enabled: true,
                    kind: load_kind,
                    target,
                    direction: dir,
                    force_n: f,
                    csys: defaults.csys,
                    distribution: defaults.distribution,
                    pressure_mpa: pressure_mpa.unwrap_or(defaults.pressure_mpa),
                    torque_nm: torque_nm.unwrap_or(defaults.torque_nm),
                    torque_coupling,
                    ref_point_mm: ref_point_mm.unwrap_or(defaults.ref_point_mm),
                    axis_dir: axis_dir.unwrap_or(defaults.axis_dir),
                    axis_origin_mm: None,
                    torque_axis_dir: *axis_dir,
                    fluid_density_kg_m3: fluid_density_kg_m3
                        .unwrap_or(defaults.fluid_density_kg_m3),
                    gravity_m_s2: gravity_m_s2.unwrap_or(defaults.gravity_m_s2),
                    compressive_only: compressive_only.unwrap_or(defaults.compressive_only),
                    bearing_load_dir: bearing_load_dir.unwrap_or(defaults.bearing_load_dir),
                    bearing_profile: defaults.bearing_profile,
                    bearing_total_force_n: bearing_total_force_n
                        .unwrap_or(defaults.bearing_total_force_n),
                    remote_moment_nm: moment_nm.unwrap_or(defaults.remote_moment_nm),
                    remote_coupling,
                    omega_rad_s: omega_rad_s.unwrap_or(defaults.omega_rad_s),
                    alpha_rad_s2: alpha_rad_s2.unwrap_or(defaults.alpha_rad_s2),
                });
                let idx = self.sim_setup.loads.len() - 1;
                self.sim_setup.active_load_idx = idx;
                self.sim_setup.loads_section_open = true;
                self.sim_setup.expanded_load_id = Some(id);
                self.sim_setup.expanded_support_id = None;
                self.sim_setup.sync_items_to_legacy();
                self.inspector = InspectorPanel::SimSetup;
                self.update_sim_overlay_arrows();
                self.bump_sketch_revision();
                (
                    format!("Added {} load '{item_name}'", load_kind.label()),
                    json!({
                        "id": id,
                        "index": idx,
                        "count": self.sim_setup.loads.len(),
                        "kind": load_kind.slug(),
                    }),
                )
            }
            StudioAction::SimRemoveLoad { index, id } => {
                self.action_sim_remove_load(*index, *id)?
            }
            StudioAction::SimSelectLoad { index } => self.action_sim_select_load(*index)?,
            StudioAction::SimSetMeshControl {
                face_set,
                body_id,
                face_index,
                patch_kind,
                center_mm,
                diameter_mm,
                width_mm,
                height_mm,
                tangent_u,
                point_mm,
                target_edge_mm,
                growth_rate,
                radius_mm,
                name,
                clear,
            } => {
                if !target_edge_mm.is_finite() || *target_edge_mm <= 0.0 {
                    return Err(AppError::Cli(format!(
                        "target_edge_mm must be finite and > 0, got {target_edge_mm}"
                    )));
                }
                let target = resolve_axp_sim_target(
                    self,
                    face_set.as_deref(),
                    *body_id,
                    *face_index,
                    patch_kind.as_deref(),
                    *center_mm,
                    *diameter_mm,
                    *width_mm,
                    *height_mm,
                    *tangent_u,
                    *point_mm,
                    true,
                    false,
                )?;
                if clear.unwrap_or(false) {
                    self.sim_setup.mesh_controls.clear();
                }
                let id = self.sim_setup.next_mesh_control_id();
                let item_name = name.clone().unwrap_or_else(|| format!("Mesh Control {id}"));
                self.sim_setup.mesh_controls.push(SimMeshControlItem {
                    id,
                    name: item_name.clone(),
                    enabled: true,
                    target,
                    target_edge_mm: *target_edge_mm,
                    growth_rate: growth_rate.unwrap_or(1.35),
                    radius_mm: *radius_mm,
                });
                self.inspector = InspectorPanel::SimSetup;
                self.bump_sketch_revision();
                (
                    format!("Added mesh control '{item_name}' ({target_edge_mm:.2} mm)"),
                    json!({
                        "id": id,
                        "count": self.sim_setup.mesh_controls.len(),
                        "target_edge_mm": target_edge_mm,
                    }),
                )
            }
            StudioAction::CamOpenSetup => self.action_cam_open_setup()?,
            StudioAction::CamSimulateStock => self.action_cam_simulate_stock()?,
            StudioAction::CamSetDialect { dialect } => self.action_cam_set_dialect(dialect)?,
            StudioAction::CamToggleOverlay { backplot, stock } => {
                self.action_cam_toggle_overlay(*backplot, *stock)?
            }
            StudioAction::MotionOpenSetup => self.action_motion_open_setup()?,
            StudioAction::MotionAddJoint {
                name,
                kind,
                parent_body,
                child_body,
                axis,
                torque_nm,
                force_n,
                stiffness_n_per_m,
            } => {
                let parsed = crate::motion::parse_motion_joint_kind(kind)?;
                let id = self.add_motion_joint(crate::motion::MotionJointCreateSpec {
                    name: name.clone(),
                    kind: parsed,
                    parent_body: parent_body.map(BodyId),
                    child_body: BodyId(*child_body),
                    axis: *axis,
                    motor_torque_nm: *torque_nm,
                    force_n: *force_n,
                    stiffness_n_per_m: *stiffness_n_per_m,
                })?;
                self.inspector = InspectorPanel::MotionSetup;
                let summary = format!("Added {} joint #{id}", parsed.label());
                self.toast = Some((false, summary.clone()));
                (
                    summary,
                    json!({
                        "id": id,
                        "joint_count": self.motion.joints.len(),
                    }),
                )
            }
            StudioAction::MotionSimulate {
                duration_s,
                time_step_s,
                gravity_m_s2,
            } => self.action_motion_simulate(*duration_s, *time_step_s, *gravity_m_s2)?,
            StudioAction::MotionScrub { step } => self.action_motion_scrub(*step)?,
            StudioAction::MotionReset => self.action_motion_reset()?,
            StudioAction::MotionTogglePlay => self.action_motion_toggle_play()?,
            StudioAction::MotionSetBodyFixed { body_id, fixed } => {
                let bid = BodyId(*body_id);
                let exists = self.scene.bodies.contains_key(&bid)
                    || self
                        .last_eval
                        .as_deref()
                        .is_some_and(|ev| ev.bodies.contains_key(&bid))
                    || self.assembly_components.contains_key(&bid)
                    || self.bodies.iter().any(|b| b.id == *body_id);
                if !exists {
                    return Err(AppError::Cli(format!(
                        "motion body {body_id} does not exist in active scene"
                    )));
                }
                if *fixed {
                    self.motion.fixed_bodies.insert(bid);
                } else {
                    self.motion.fixed_bodies.remove(&bid);
                }
                let summary = if *fixed {
                    format!("Pinned body #{body_id} to ground")
                } else {
                    format!("Unpinned body #{body_id} from ground")
                };
                self.toast = Some((false, summary.clone()));
                self.bump_sketch_revision();
                (
                    summary,
                    json!({
                        "body_id": body_id,
                        "fixed": fixed,
                        "fixed_count": self.motion.fixed_bodies.len(),
                    }),
                )
            }
            StudioAction::ToolSetupSetParam { param, value } => {
                self.set_tool_setup_param(param, value)?;
                (
                    format!("Set ToolSetup {param} = {value}"),
                    json!({
                        "param": param,
                        "value": value,
                    }),
                )
            }
            StudioAction::ToolSetupApply => {
                let title = match self.inspector {
                    InspectorPanel::ToolSetup(ref setup) => setup.kind.title(),
                    _ => return Err(AppError::Cli("no tool setup panel is active".to_owned())),
                };
                self.apply_tool_setup()?;
                (
                    format!("Applied {title}"),
                    json!({
                        "tool": title,
                        "body_count": self.bodies.len(),
                        "mate_count": self.assembly_mates.len(),
                    }),
                )
            }
            StudioAction::AssistantOptimizeDesign {
                min_fos,
                max_disp_mm,
                max_mass_g,
                target_param,
                max_iters,
                material,
                load_newtons,
                fixed_set,
                load_set,
                target_edge_mm,
            } => self.action_assistant_optimize_design(
                *min_fos,
                *max_disp_mm,
                *max_mass_g,
                target_param.as_deref(),
                *max_iters,
                super::super::OptimizeSimOverrides {
                    material: material.clone(),
                    load_newtons: *load_newtons,
                    fixed_set: fixed_set.clone(),
                    load_set: load_set.clone(),
                    target_edge_mm: *target_edge_mm,
                },
                actor,
            )?,
            StudioAction::UiClick { .. }
            | StudioAction::UiType { .. }
            | StudioAction::UiSelectOption { .. }
            | StudioAction::UiKeyPress { .. } => {
                return Err(AppError::Cli(format!(
                    "action `{}` requires a mounted UI renderer (`PersistentStudioRenderer`)",
                    action.action_name()
                )));
            }
        };

        if !calibr_axp::is_tutorial_control_action(action)
            && let Some(pred) = self
                .active_tutorial
                .as_ref()
                .and_then(crate::state::OnboardingTutorial::current_step_ref)
                .and_then(|step| step.predicate.as_ref())
                .cloned()
            && crate::state::OnboardingTutorial::evaluate_predicate(&pred, self)
        {
            self.advance_tutorial_step();
        }

        self.sync_automation();
        #[cfg(not(target_arch = "wasm32"))]
        self.sync_live_axp_engine();
        let snapshot = build_studio_automation_state(self);
        let phase = if actor == ActorKind::Human {
            ActivityPhase::PointerActive {
                action: action.action_name().to_owned(),
            }
        } else {
            ActivityPhase::ViewportUpdated {
                view_label: snapshot.active_view.view_label.clone(),
                entity_count: snapshot.body_count,
            }
        };
        let detail = Some(format!("{}: {summary}", action.action_name()));
        self.publish_activity(actor, phase, detail);

        Ok(StudioActionResult {
            ok: true,
            summary,
            toast: self.toast.as_ref().map(|(_, msg)| msg.clone()),
            state: Some(snapshot),
            data,
        })
    }
}
