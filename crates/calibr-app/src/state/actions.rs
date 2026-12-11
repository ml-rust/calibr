//! Unified [`StudioAction`] dispatcher on [`StudioState`] serving interactive GUI widgets,
//! loopback AXP clients, and in-process AXP capabilities (`calibr.ui.action`).

use std::path::Path;

use calibr::model::{BodyId, FeatureId};
use calibr::sketch::SketchConstraint;
use calibr::view::{NavPreset, ShadingMode, StandardView};
use calibr_axp::{ActivityPhase, ActorKind, StudioAction, StudioActionResult};
use serde_json::json;

use super::{
    CopilotPlaybookKind, CopilotTab, FeatureBuilderKind, InspectorPanel, MakerShapeKind,
    StudioState, WorkspaceMode, WorkspaceProfile,
};
use crate::automation::build_studio_automation_state;
use crate::components::icons::CadIcon;
use crate::components::tool_strip::{execute_toolbar_action, resolve_toolbar_spec};
use crate::document::export_scene_with_eval_and_meshes;
use crate::error::AppError;
fn parse_workspace_mode(raw: &str) -> Result<WorkspaceMode, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "part" | "modeling" => Ok(WorkspaceMode::Part),
        "surface" => Ok(WorkspaceMode::Surface),
        "sketch" => Ok(WorkspaceMode::Sketch),
        "assembly" => Ok(WorkspaceMode::Assembly),
        "drawing" => Ok(WorkspaceMode::Drawing),
        "sheetmetal" | "sheet_metal" | "sheet-metal" | "sheet metal" => {
            Ok(WorkspaceMode::SheetMetal)
        }
        "sim" | "simulation" => Ok(WorkspaceMode::Sim),
        "inspect" => Ok(WorkspaceMode::Inspect),
        "render" => Ok(WorkspaceMode::Render),
        other => Err(AppError::Cli(format!(
            "unknown workspace '{other}'; expected part, surface, sketch, assembly, drawing, sheetmetal, sim, inspect, or render"
        ))),
    }
}

fn parse_workspace_profile(raw: &str) -> Result<WorkspaceProfile, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mcad" => Ok(WorkspaceProfile::Mcad),
        "direct" => Ok(WorkspaceProfile::Direct),
        "maker" => Ok(WorkspaceProfile::Maker),
        "drafting2d" | "drafting_2d" | "drafting 2d" => Ok(WorkspaceProfile::Drafting2d),
        "simcam" | "sim_cam" | "sim/cam" => Ok(WorkspaceProfile::SimCam),
        "viz" => Ok(WorkspaceProfile::Viz),
        other => Err(AppError::Cli(format!(
            "unknown profile '{other}'; expected mcad, direct, maker, drafting2d, simcam, or viz"
        ))),
    }
}

fn parse_sketch_tool(raw: &str) -> Result<CadIcon, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "line" => Ok(CadIcon::Line),
        "rect" | "rectangle" => Ok(CadIcon::Rectangle),
        "circle" => Ok(CadIcon::Circle),
        "arc" => Ok(CadIcon::Arc),
        "spline" => Ok(CadIcon::Spline),
        other => Err(AppError::Cli(format!(
            "unknown sketch tool '{other}'; expected line, rect, circle, arc, or spline"
        ))),
    }
}

fn parse_feature_builder_kind(raw: &str) -> Result<FeatureBuilderKind, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "extrude" => Ok(FeatureBuilderKind::Extrude),
        "cut" => Ok(FeatureBuilderKind::Cut),
        "revolve" => Ok(FeatureBuilderKind::Revolve),
        "hole" => Ok(FeatureBuilderKind::Hole),
        "fillet" => Ok(FeatureBuilderKind::Fillet),
        "chamfer" => Ok(FeatureBuilderKind::Chamfer),
        "shell" => Ok(FeatureBuilderKind::Shell),
        "draft" => Ok(FeatureBuilderKind::Draft),
        other => Err(AppError::Cli(format!(
            "unknown feature builder kind '{other}'; expected extrude, cut, revolve, hole, fillet, chamfer, shell, or draft"
        ))),
    }
}

fn parse_maker_shape(raw: &str) -> Result<MakerShapeKind, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "box" => Ok(MakerShapeKind::Box),
        "cylinder" => Ok(MakerShapeKind::Cylinder),
        "sphere" => Ok(MakerShapeKind::Sphere),
        "cone" => Ok(MakerShapeKind::Cone),
        "torus" => Ok(MakerShapeKind::Torus),
        "wedge" => Ok(MakerShapeKind::Wedge),
        "prism" => Ok(MakerShapeKind::Prism),
        "text3d" | "text_3d" | "text-3d" | "text 3d" => Ok(MakerShapeKind::Text3d),
        other => Err(AppError::Cli(format!(
            "unknown maker shape '{other}'; expected box, cylinder, sphere, cone, torus, wedge, prism, or text3d"
        ))),
    }
}

fn parse_copilot_tab(raw: &str) -> Result<CopilotTab, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "chat" => Ok(CopilotTab::Chat),
        "playbooks" | "playbook" | "library" => Ok(CopilotTab::Playbooks),
        "settings" => Ok(CopilotTab::Settings),
        other => Err(AppError::Cli(format!(
            "unknown assistant tab '{other}'; expected chat, playbooks, or settings"
        ))),
    }
}

fn parse_copilot_playbook(raw: &str) -> Result<CopilotPlaybookKind, AppError> {
    let norm = raw.trim().to_ascii_lowercase();
    for kind in CopilotPlaybookKind::ALL {
        if kind.title().to_ascii_lowercase() == norm {
            return Ok(kind);
        }
    }
    let slug: String = norm
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    match slug.trim_matches('_') {
        "pre_release_drawing_review" | "drawing_review" => {
            Ok(CopilotPlaybookKind::PreReleaseDrawingReview)
        }
        "sketch_and_rebuild_tutor" | "sketch_rebuild_tutor" | "sketch_tutor" => {
            Ok(CopilotPlaybookKind::SketchAndRebuildTutor)
        }
        "hygiene_audit" | "hygiene" => Ok(CopilotPlaybookKind::HygieneAudit),
        "tooling_review" | "tooling" => Ok(CopilotPlaybookKind::ToolingReview),
        "dfm_check_and_fix" | "dfm_check_fix" | "dfm" => Ok(CopilotPlaybookKind::DfmCheckAndFix),
        "run_fea_and_reinforce" | "fea_and_reinforce" | "fea" => {
            Ok(CopilotPlaybookKind::RunFeaAndReinforce)
        }
        "clean_scan_stl_to_brep" | "clean_scan_stl" | "scan_to_brep" => {
            Ok(CopilotPlaybookKind::CleanScanStlToBrep)
        }
        "knit_surface_to_solid" | "knit_surface" => Ok(CopilotPlaybookKind::KnitSurfaceToSolid),
        "send_to_3d_printer" | "send_to_slicer" | "3d_printer" => {
            Ok(CopilotPlaybookKind::SendTo3dPrinter)
        }
        other => Err(AppError::Cli(format!(
            "unknown assistant playbook '{other}'; expected one of pre_release_drawing_review, sketch_and_rebuild_tutor, hygiene_audit, tooling_review, dfm_check_and_fix, run_fea_and_reinforce, clean_scan_stl_to_brep, knit_surface_to_solid, or send_to_3d_printer"
        ))),
    }
}

fn canonical_export_format(raw: &str) -> Result<&'static str, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "step" | "stp" | "step ap242" | "step_ap242" | "step-ap242" => Ok("STEP AP242"),
        "iges" | "igs" => Ok("IGES"),
        "stl" => Ok("STL"),
        "3mf" => Ok("3MF"),
        "obj" => Ok("OBJ"),
        "glb" | "gltf" => Ok("GLB"),
        "dxf" => Ok("DXF"),
        "svg" => Ok("SVG"),
        other => Err(AppError::Cli(format!(
            "unknown export format '{other}'; expected STEP, IGES, STL, 3MF, OBJ, GLB, DXF, or SVG"
        ))),
    }
}

fn parse_standard_view(raw: &str) -> Result<StandardView, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "front" => Ok(StandardView::Front),
        "back" => Ok(StandardView::Back),
        "left" => Ok(StandardView::Left),
        "right" => Ok(StandardView::Right),
        "top" => Ok(StandardView::Top),
        "bottom" => Ok(StandardView::Bottom),
        "iso" | "isometric" => Ok(StandardView::Isometric),
        other => Err(AppError::Cli(format!(
            "unknown standard view '{other}'; expected front, back, left, right, top, bottom, or iso"
        ))),
    }
}

fn parse_shading_mode(raw: &str) -> Result<ShadingMode, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "shadedwithedges" | "shaded_with_edges" | "shaded + edges" | "shaded" => {
            Ok(ShadingMode::ShadedWithEdges)
        }
        "realisticpbr" | "realistic_pbr" | "realistic pbr" | "pbr" => Ok(ShadingMode::RealisticPbr),
        "wireframe" => Ok(ShadingMode::Wireframe),
        "hiddenline" | "hidden_line" | "hidden line" | "hidden line (hlr)" | "hlr" => {
            Ok(ShadingMode::HiddenLine)
        }
        "zebra" | "zebra stripes" => Ok(ShadingMode::Zebra),
        "curvature" => Ok(ShadingMode::Curvature),
        "draftangle" | "draft_angle" | "draft angle" => Ok(ShadingMode::DraftAngle),
        other => Err(AppError::Cli(format!(
            "unknown shading mode '{other}'; expected ShadedWithEdges, RealisticPbr, Wireframe, HiddenLine, Zebra, Curvature, or DraftAngle"
        ))),
    }
}

fn parse_bool_flag(raw: &str) -> Result<bool, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(AppError::Cli(format!(
            "invalid boolean value '{other}'; expected true or false"
        ))),
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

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
                    "edge_mode" => {
                        let norm = value.trim().to_ascii_lowercase();
                        if !matches!(norm.as_str(), "sharp" | "selected" | "all") {
                            return Err(AppError::Cli(format!(
                                "invalid edge_mode '{value}'; expected sharp, selected, or all"
                            )));
                        }
                        fb.edge_mode = norm;
                    }
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown feature builder parameter '{other}'; expected primary, secondary, tertiary, symmetric, through_all, or edge_mode"
                        )));
                    }
                }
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
                (
                    if undone {
                        "Undid last edit".to_owned()
                    } else {
                        "Nothing to undo".to_owned()
                    },
                    json!({
                        "undone": undone,
                        "undo_remaining": self.history.undo_stack.undo_len(),
                        "redo_remaining": self.history.undo_stack.redo_len(),
                    }),
                )
            }
            StudioAction::DocRedo => {
                let redone = self.redo()?;
                (
                    if redone {
                        "Redid edit".to_owned()
                    } else {
                        "Nothing to redo".to_owned()
                    },
                    json!({
                        "redone": redone,
                        "undo_remaining": self.history.undo_stack.undo_len(),
                        "redo_remaining": self.history.undo_stack.redo_len(),
                    }),
                )
            }
            StudioAction::DocReset => {
                self.create_new_document_for_mode(WorkspaceMode::Part);
                self.doc_title = "untitled.calibr".to_owned();
                self.toast = Some((false, "Reset document to blank state".to_owned()));
                (
                    "Reset document to blank state".to_owned(),
                    json!({ "reset": true, "doc_title": self.doc_title }),
                )
            }
            StudioAction::DocApplyCst { cst_source } => {
                let changed = self.sync_document_from_assistant_cst(cst_source)?;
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
                        "body_count": self.bodies.len(),
                        "feature_count": self.features.len(),
                    }),
                )
            }
            StudioAction::ParamSet { name, value } => {
                self.apply_param_edit(name, value)?;
                (
                    format!("Set parameter {name} = {value}"),
                    json!({ "name": name, "value": value }),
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
                (
                    "Closed inspector panel".to_owned(),
                    json!({ "inspector_open": self.inspector.is_docked() }),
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
                self.nav_preset = all[(idx + 1) % all.len()];
                let preset = self.nav_preset.label();
                (
                    format!("Navigation preset: {preset}"),
                    json!({ "nav_preset": preset }),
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
                let trimmed_path = path.trim();
                if trimmed_path.is_empty() {
                    return Err(AppError::Cli("export path must not be empty".to_owned()));
                }
                let out_path = Path::new(trimmed_path);
                self.export_path = trimmed_path.to_owned();
                let bytes = export_scene_with_eval_and_meshes(
                    &self.scene,
                    self.last_eval.as_deref(),
                    &self.mesh_bodies,
                    &self.converted_brep_bodies,
                    fmt,
                    &self.unit_label,
                    out_path,
                )?;
                self.inspector = InspectorPanel::Hidden;
                self.toast = Some((
                    false,
                    format!("Exported {fmt} ({bytes} B) -> {}", out_path.display()),
                ));
                (
                    format!("Exported {fmt} ({bytes} B)"),
                    json!({
                        "format": fmt,
                        "exported_path": trimmed_path,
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
        };

        self.sync_automation();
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
