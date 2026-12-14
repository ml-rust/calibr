//! Unified [`StudioAction`] dispatcher on [`StudioState`] serving interactive GUI widgets,
//! loopback AXP clients, and in-process AXP capabilities (`calibr.ui.action`).

use std::path::{Component, PathBuf};

use std::sync::Arc;

use calibr::assembly::JointId;
use calibr::draw::{export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg};
use calibr::model::{BodyId, CstPatch, FeatureDecl, FeatureId, PatchOp};
use calibr::sim::{ElementOrder, RemoteCoupling, TorqueCoupling};
use calibr::sketch::SketchConstraint;
use calibr::view::{FeaPlotMode, NavPreset, ShadingMode, StandardView};
use calibr_axp::{ActivityPhase, ActorKind, StudioAction, StudioActionResult};
use calibr_ergo::PostureMode;
use matlr::MaterialRegistry;
use serde_json::json;

use super::{
    CopilotPlaybookKind, CopilotTab, FeatureBuilderKind, InspectorPanel, MakerShapeKind,
    SimBodyMaterial, SimLoadDirection, SimLoadItem, SimLoadKind, SimMeshControlItem, SimStudyKind,
    SimSupportItem, SimSupportKind, SimTargetRegion, StudioState, WorkspaceMode, WorkspaceProfile,
};
use crate::automation::build_studio_automation_state;
use crate::components::icons::CadIcon;
use crate::components::tool_strip::{execute_toolbar_action, resolve_toolbar_spec};
use crate::document::build_hlr_drawing_sheet_from_eval;
use crate::document::export_scene_with_eval_and_meshes;
use crate::error::AppError;
use crate::render_studio::{RenderQualityPreset, execute_path_trace_render};
use crate::study::execute_design_study;

fn parse_ergo_posture(raw: &str) -> Result<PostureMode, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "standing" | "stand" => Ok(PostureMode::Standing),
        "seated" | "sit" | "sitting" => Ok(PostureMode::Seated),
        other => Err(AppError::Render(format!(
            "unknown ergonomic posture '{other}' (expected standing|seated)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_axp_sim_target(
    state: &mut StudioState,
    face_set: Option<&str>,
    body_id: Option<u64>,
    face_index: Option<u32>,
    patch_kind: Option<&str>,
    center_mm: Option<[f64; 3]>,
    diameter_mm: Option<f64>,
    width_mm: Option<f64>,
    height_mm: Option<f64>,
    tangent_u: Option<[f64; 3]>,
    point_mm: Option<[f64; 3]>,
    allow_all_bodies: bool,
    allow_empty: bool,
) -> Result<SimTargetRegion, AppError> {
    if let Some(pos_mm) = point_mm {
        if !pos_mm.iter().all(|v| v.is_finite()) {
            return Err(AppError::Cli(
                "point_mm components must be finite".to_owned(),
            ));
        }
        return Ok(SimTargetRegion::Point { pos_mm });
    }
    let face_label = match (face_set, body_id, face_index) {
        (Some(raw), _, _) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(AppError::Cli("face_set must not be empty".to_owned()));
            }
            Some(trimmed.to_owned())
        }
        (None, Some(bid), Some(fid)) => {
            state.select_face(bid, fid, false)?;
            Some(format!("Face {fid} (Body {bid})"))
        }
        (None, None, None) => None,
        _ => {
            return Err(AppError::Cli(
                "specify both body_id and face_index when targeting a face by ID".to_owned(),
            ));
        }
    };
    if let Some(pk) = patch_kind {
        let face = face_label.ok_or_else(|| {
            AppError::Cli("localized patch requires face_set or (body_id, face_index)".to_owned())
        })?;
        let center = center_mm
            .ok_or_else(|| AppError::Cli("localized patch requires center_mm".to_owned()))?;
        if !center.iter().all(|v| v.is_finite()) {
            return Err(AppError::Cli(
                "center_mm components must be finite".to_owned(),
            ));
        }
        return match pk.trim().to_ascii_lowercase().as_str() {
            "circular" => {
                let d = diameter_mm.ok_or_else(|| {
                    AppError::Cli("circular patch requires diameter_mm".to_owned())
                })?;
                if !d.is_finite() || d <= 0.0 {
                    return Err(AppError::Cli(format!(
                        "circular patch diameter_mm must be finite and > 0, got {d}"
                    )));
                }
                Ok(SimTargetRegion::CircularPatch {
                    face,
                    center_mm: center,
                    diameter_mm: d,
                })
            }
            "rect" => {
                let w = width_mm
                    .ok_or_else(|| AppError::Cli("rect patch requires width_mm".to_owned()))?;
                let h = height_mm
                    .ok_or_else(|| AppError::Cli("rect patch requires height_mm".to_owned()))?;
                if !w.is_finite() || w <= 0.0 || !h.is_finite() || h <= 0.0 {
                    return Err(AppError::Cli(
                        "rect patch width_mm and height_mm must be finite and > 0".to_owned(),
                    ));
                }
                let tu = tangent_u.unwrap_or([1.0, 0.0, 0.0]);
                if !tu.iter().all(|v| v.is_finite()) {
                    return Err(AppError::Cli(
                        "tangent_u components must be finite".to_owned(),
                    ));
                }
                Ok(SimTargetRegion::RectPatch {
                    face,
                    center_mm: center,
                    width_mm: w,
                    height_mm: h,
                    tangent_u: tu,
                })
            }
            other => Err(AppError::Cli(format!(
                "unknown patch_kind '{other}'; expected circular or rect"
            ))),
        };
    }
    if let Some(face) = face_label {
        return Ok(SimTargetRegion::Faces(vec![face]));
    }
    if allow_all_bodies {
        return Ok(SimTargetRegion::AllBodies);
    }
    if let Some(&(bid, fid)) = state.scene.selection.selected_faces.iter().next() {
        return Ok(SimTargetRegion::Faces(vec![format!(
            "Face {} (Body {})",
            fid.index(),
            bid.0
        )]));
    }
    if allow_empty {
        return Ok(SimTargetRegion::Faces(Vec::new()));
    }
    Err(AppError::Cli(
        "specify face_set, (body_id, face_index), or select a face".to_owned(),
    ))
}

fn parse_render_quality_preset(raw: &str) -> Result<RenderQualityPreset, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "draft" => Ok(RenderQualityPreset::Draft),
        "studio" => Ok(RenderQualityPreset::Studio),
        "production" | "prod" => Ok(RenderQualityPreset::Production),
        other => Err(AppError::Render(format!(
            "unknown render quality preset '{other}' (expected draft|studio|production)"
        ))),
    }
}
pub(crate) fn parse_workspace_mode(raw: &str) -> Result<WorkspaceMode, AppError> {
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
        "cam" | "cnc" => Ok(WorkspaceMode::Cam),
        "motion" | "mbd" => Ok(WorkspaceMode::Motion),
        "inspect" => Ok(WorkspaceMode::Inspect),
        "render" => Ok(WorkspaceMode::Render),
        other => Err(AppError::Cli(format!(
            "unknown workspace '{other}'; expected part, surface, sketch, assembly, drawing, sheetmetal, sim, cam, motion, inspect, or render"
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
        "slot" => Ok(CadIcon::Slot),
        "polygon" => Ok(CadIcon::Polygon),
        "ellipse" => Ok(CadIcon::Ellipse),
        other => Err(AppError::Cli(format!(
            "unknown sketch tool '{other}'; expected line, rect, circle, arc, spline, slot, polygon, or ellipse"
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
        "pdf" | "pdf/a-2b" | "pdfa" | "pdfa2b" | "pdf-a-2b" => Ok("PDF/A-2b"),
        other => Err(AppError::Cli(format!(
            "unknown export format '{other}'; expected STEP, IGES, STL, 3MF, OBJ, GLB, DXF, SVG, or PDF/A-2b"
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
    pub(super) fn confine_external_output_path(
        &self,
        raw_path: &str,
        actor: ActorKind,
    ) -> Result<PathBuf, AppError> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(AppError::Cli(
                "output path must not be empty or contain NUL bytes".to_owned(),
            ));
        }
        let candidate = PathBuf::from(trimmed);
        if actor == ActorKind::Human {
            return Ok(candidate);
        }
        if candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(AppError::Cli(format!(
                "external output path must not contain parent traversal ('..'): {trimmed}"
            )));
        }
        let workspace_root = self.assistant_workspace_root();
        let resolved = if candidate.is_absolute() {
            candidate
        } else {
            workspace_root.join(&candidate)
        };
        let mut allowed_roots = Vec::with_capacity(3);
        if let Ok(canon) = workspace_root.canonicalize() {
            allowed_roots.push(canon);
        }
        if let Ok(cwd) = std::env::current_dir().and_then(|d| d.canonicalize())
            && !allowed_roots.contains(&cwd)
        {
            allowed_roots.push(cwd);
        }
        if let Ok(tmp) = std::env::temp_dir().canonicalize()
            && !allowed_roots.contains(&tmp)
        {
            allowed_roots.push(tmp);
        }
        // Walk up to the nearest existing ancestor and canonicalize it to block symlink escapes.
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        let mut ancestor = resolved.as_path();
        let canonical_base = loop {
            match std::fs::symlink_metadata(ancestor) {
                Ok(_) => {
                    break ancestor.canonicalize().map_err(|err| {
                        AppError::Cli(format!("invalid output path '{trimmed}': {err}"))
                    })?;
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(AppError::Cli(format!(
                        "invalid output path '{trimmed}': {err}"
                    )));
                }
            }
            let Some(name) = ancestor.file_name() else {
                return Err(AppError::Cli(format!(
                    "external output path has no existing root ancestor: {trimmed}"
                )));
            };
            tail.push(name.to_os_string());
            let Some(parent) = ancestor.parent() else {
                return Err(AppError::Cli(format!(
                    "external output path has no parent directory: {trimmed}"
                )));
            };
            ancestor = parent;
        };
        let mut normalized = canonical_base;
        for seg in tail.into_iter().rev() {
            normalized.push(seg);
        }
        if !allowed_roots
            .iter()
            .any(|root| normalized.starts_with(root) && normalized != *root)
        {
            return Err(AppError::Cli(format!(
                "external output path '{trimmed}' escapes workspace and temp roots"
            )));
        }
        Ok(normalized)
    }

    pub(super) fn confine_workspace_read_path(
        &self,
        raw_path: &str,
        actor: ActorKind,
    ) -> Result<PathBuf, AppError> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(AppError::Cli(
                "input path must not be empty or contain NUL bytes".to_owned(),
            ));
        }
        if actor == ActorKind::Human {
            return Ok(PathBuf::from(trimmed));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let root = self.assistant_workspace_root();
            calibr_axp::resolve_workspace_input_path(&root, trimmed)
                .map_err(|err| AppError::Cli(err.to_string()))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(AppError::Cli(
                "workspace file access is unavailable on wasm32".to_owned(),
            ))
        }
    }

    pub(super) fn confine_workspace_write_path(
        &self,
        raw_path: &str,
        actor: ActorKind,
    ) -> Result<PathBuf, AppError> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(AppError::Cli(
                "output path must not be empty or contain NUL bytes".to_owned(),
            ));
        }
        if actor == ActorKind::Human {
            return Ok(PathBuf::from(trimmed));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let root = self.assistant_workspace_root();
            calibr_axp::resolve_workspace_output_path(&root, trimmed)
                .map_err(|err| AppError::Cli(err.to_string()))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(AppError::Cli(
                "workspace file access is unavailable on wasm32".to_owned(),
            ))
        }
    }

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
            StudioAction::SimApplyMaterial { slug } => {
                let first_body = self
                    .bodies
                    .iter()
                    .find(|b| !self.hole_bodies.contains(&b.id) && !b.is_open_surface)
                    .map(|b| BodyId(b.id))
                    .or_else(|| {
                        self.last_eval
                            .as_ref()
                            .and_then(|e| e.bodies.keys().next().copied())
                    });
                let target_body = self.sim_setup.material_modal_target_body;
                if !self
                    .sim_setup
                    .apply_matlr_preset_for_body(target_body, first_body, slug)
                {
                    return Err(AppError::Render(format!(
                        "unknown matlr material preset '{slug}'"
                    )));
                }
                let applied = target_body.map_or_else(
                    || SimBodyMaterial::from_setup_default(&self.sim_setup),
                    |bid| self.sim_setup.effective_material_for_body(bid),
                );
                self.sim_setup.material_modal_target_body = None;
                self.material_library_modal.open = false;
                self.text_input_focused = false;
                self.bump_sketch_revision();
                self.toast = Some((false, format!("Material: {}", applied.material_name)));
                (
                    format!("Applied FEA material preset '{}'", applied.material_name),
                    json!({
                        "material_id": applied.material_id,
                        "material_name": applied.material_name,
                        "youngs_modulus_mpa": applied.youngs_modulus_mpa,
                        "poissons_ratio": applied.poissons_ratio,
                        "yield_mpa": applied.yield_strength_mpa,
                        "body_id": target_body.map(|b| b.0),
                    }),
                )
            }
            StudioAction::SimGenerateMesh => {
                let (nodes, elements) = self.sim_generate_mesh()?;
                (
                    format!("Generated FEA mesh ({nodes} nodes, {elements} elements)"),
                    json!({
                        "nodes": nodes,
                        "elements": elements,
                    }),
                )
            }
            StudioAction::SimRunFea => {
                let von_mises_mpa = self.run_live_fea()?;
                (
                    format!("FEA solve complete (max von Mises {von_mises_mpa:.2} MPa)"),
                    json!({
                        "von_mises_mpa": von_mises_mpa,
                        "min_fos": self.sim_setup.min_fos,
                        "buckling_load_factor": self.sim_setup.buckling_load_factor,
                        "modal_frequency_count": self.sim_setup.modal_frequencies_hz.len(),
                    }),
                )
            }
            StudioAction::DesignStudyRefresh => {
                self.refresh_design_study_variables();
                let var_names: Vec<&str> = self
                    .design_study
                    .variables
                    .iter()
                    .map(|v| v.name.as_str())
                    .collect();
                (
                    format!(
                        "Refreshed {} design study variable(s)",
                        self.design_study.variables.len()
                    ),
                    json!({
                        "variable_count": self.design_study.variables.len(),
                        "variables": var_names,
                    }),
                )
            }
            StudioAction::DesignStudyRun => {
                if self.design_study.variables.is_empty() {
                    self.refresh_design_study_variables();
                }
                let (input, stamp) = self
                    .prepare_design_study_input_stamped(None)
                    .map_err(AppError::Render)?;
                let result = match execute_design_study(input) {
                    Ok(res) => res,
                    Err(err) => {
                        let _ = self.fail_design_study_if_active(stamp, &err);
                        return Err(AppError::Render(err));
                    }
                };
                let eval_count = result.total_evaluations;
                let pareto_count = result.pareto_front.len();
                let infeasible_count = result.infeasible_geometry_count;
                self.apply_design_study_result(result);
                (
                    format!("Design study complete ({eval_count} evals, {pareto_count} Pareto)"),
                    json!({
                        "eval_count": eval_count,
                        "pareto_count": pareto_count,
                        "infeasible_count": infeasible_count,
                    }),
                )
            }
            StudioAction::DesignStudyCancel => {
                self.cancel_design_study();
                (
                    "Cancelled design study".to_owned(),
                    json!({
                        "running": self.design_study.running,
                    }),
                )
            }
            StudioAction::ErgoRecompute => {
                self.ergo.enabled = true;
                self.recompute_ergonomics();
                let (rula_score, reba_score, ergo_risk_level, reach_ok) =
                    if let Some(report) = self.ergo.report {
                        (
                            Some(report.rula.grand_score),
                            Some(report.reba.grand_score),
                            format!("{:?}", report.reba.risk_level),
                            report.reach.target_in_secondary,
                        )
                    } else {
                        (None, None, "None".to_owned(), false)
                    };
                (
                    format!("Recomputed ergonomics (risk {ergo_risk_level})"),
                    json!({
                        "enabled": self.ergo.enabled,
                        "posture": format!("{:?}", self.ergo.posture),
                        "rula_score": rula_score,
                        "reba_score": reba_score,
                        "ergo_risk_level": ergo_risk_level,
                        "within_secondary_reach": reach_ok,
                    }),
                )
            }
            StudioAction::ErgoSetPosture { posture } => {
                let mode = parse_ergo_posture(posture)?;
                self.ergo.posture = mode;
                self.ergo.enabled = true;
                self.recompute_ergonomics();
                let ergo_risk_level = self
                    .ergo
                    .report
                    .map(|r| format!("{:?}", r.reba.risk_level))
                    .unwrap_or_else(|| "None".to_owned());
                (
                    format!("Set ergonomic posture to {mode:?}"),
                    json!({
                        "posture": format!("{mode:?}"),
                        "ergo_risk_level": ergo_risk_level,
                    }),
                )
            }
            StudioAction::PrintPreflightRecompute => {
                self.recompute_print_preflight();
                let (ready_to_print, body_count, overhang_triangles, floating_bodies) =
                    if let Some(report) = &self.print_preflight.report {
                        let overhangs: usize = report
                            .bodies
                            .iter()
                            .map(|b| b.overhang_triangle_count)
                            .sum();
                        let floating = report
                            .bodies
                            .iter()
                            .filter(|b| b.floating_above_bed)
                            .count();
                        (
                            report.ready_to_print,
                            report.bodies.len(),
                            overhangs,
                            floating,
                        )
                    } else {
                        (false, 0, 0, 0)
                    };
                (
                    format!(
                        "Print pre-flight complete ({body_count} bodies, ready={ready_to_print})"
                    ),
                    json!({
                        "ready_to_print": ready_to_print,
                        "body_count": body_count,
                        "overhang_triangles": overhang_triangles,
                        "floating_bodies": floating_bodies,
                    }),
                )
            }
            StudioAction::PrintPreflightClearHighlights => {
                self.clear_print_preflight_highlights();
                (
                    "Cleared print pre-flight highlights".to_owned(),
                    json!({
                        "overlay_count": self.scene.overlays.len(),
                    }),
                )
            }
            StudioAction::RenderStudioSetQuality { preset } => {
                let parsed = parse_render_quality_preset(preset)?;
                if self.render_studio.running {
                    return Err(AppError::Render(
                        "cannot change render quality while a render job is running".to_owned(),
                    ));
                }
                self.render_studio.preset = parsed;
                self.render_studio.target_samples = parsed.target_samples();
                let (w, h) = parsed.dimensions();
                (
                    format!("Set Render Studio quality to {}", parsed.label()),
                    json!({
                        "preset": parsed.label(),
                        "render_size": [w, h],
                        "target_samples": parsed.target_samples(),
                    }),
                )
            }
            StudioAction::RenderStudioRun { output_path } => {
                let confined_output = match output_path {
                    Some(raw) => Some(
                        self.confine_external_output_path(raw, actor)?
                            .display()
                            .to_string(),
                    ),
                    None => None,
                };
                let (input, stamp) = self
                    .prepare_render_job_input_stamped(confined_output)
                    .map_err(AppError::Render)?;
                let output = match execute_path_trace_render(input) {
                    Ok(out) => out,
                    Err(err) => {
                        let _ = self.fail_render_job_if_active(stamp, &err);
                        return Err(AppError::Render(err));
                    }
                };
                let width = output.width;
                let height = output.height;
                let samples_completed = output.samples_completed;
                let saved_path = output.output_path.clone();
                self.apply_render_job_output(output);
                (
                    format!("Rendered {width}x{height} ({samples_completed} spp)"),
                    json!({
                        "render_size": [width, height],
                        "samples_completed": samples_completed,
                        "output_path": saved_path,
                    }),
                )
            }
            StudioAction::RenderStudioCancel => {
                self.cancel_render_job();
                (
                    "Cancelled Render Studio job".to_owned(),
                    json!({
                        "running": self.render_studio.running,
                    }),
                )
            }
            StudioAction::DocSave { path } => {
                let resolved = self.confine_workspace_write_path(path, actor)?;
                let is_calibr = resolved
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("calibr"));
                if !is_calibr {
                    return Err(AppError::Cli(format!(
                        "doc_save requires a .calibr file extension, got '{}'",
                        resolved.display()
                    )));
                }
                if let Some(parent) = resolved.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                let bytes_written = self.save_document(&resolved)?;
                let rev = self.geometry_revision;
                (
                    format!("Saved {} ({bytes_written} B)", resolved.display()),
                    json!({
                        "path": resolved.display().to_string(),
                        "bytes_written": bytes_written,
                        "revision": rev,
                        "revision_tag": format!("rev-{rev}"),
                    }),
                )
            }
            StudioAction::DocOpen { path } => {
                let resolved = self.confine_workspace_read_path(path, actor)?;
                if !resolved.is_file() {
                    return Err(AppError::Cli(format!(
                        "document path is not an existing file: '{}'",
                        resolved.display()
                    )));
                }
                let ext = resolved
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                let supported = matches!(
                    ext.as_str(),
                    "calibr"
                        | "step"
                        | "stp"
                        | "igs"
                        | "iges"
                        | "stl"
                        | "3mf"
                        | "obj"
                        | "fcstd"
                        | "f3d"
                        | "f3z"
                        | "3dm"
                        | "svg"
                        | "dxf"
                        | "glb"
                        | "gltf"
                );
                if !supported {
                    return Err(AppError::Cli(format!(
                        "unsupported CAD file extension '.{ext}' for '{}'",
                        resolved.display()
                    )));
                }
                self.open_file(&resolved)?;
                let rev = self.geometry_revision;
                (
                    format!("Opened {}", resolved.display()),
                    json!({
                        "path": resolved.display().to_string(),
                        "body_count": self.scene.bodies.len(),
                        "feature_count": self.features.len(),
                        "revision": rev,
                        "revision_tag": format!("rev-{rev}"),
                    }),
                )
            }
            StudioAction::SelectBody { body_id, append } => {
                self.select_body(*body_id, *append)?;
                let bodies: Vec<u64> = self
                    .scene
                    .selection
                    .selected_bodies
                    .iter()
                    .map(|b| b.0)
                    .collect();
                (
                    format!("Selected {}", self.selection_label),
                    json!({
                        "body_id": body_id,
                        "append": append,
                        "selected_bodies": bodies,
                        "selection_label": self.selection_label,
                    }),
                )
            }
            StudioAction::SelectFace {
                body_id,
                face_index,
                append,
            } => {
                self.select_face(*body_id, *face_index, *append)?;
                let faces: Vec<[u64; 2]> = self
                    .scene
                    .selection
                    .selected_faces
                    .iter()
                    .map(|&(bid, fid)| [bid.0, u64::from(fid.index())])
                    .collect();
                (
                    format!("Selected {}", self.selection_label),
                    json!({
                        "body_id": body_id,
                        "face_index": face_index,
                        "append": append,
                        "selected_faces": faces,
                        "selection_label": self.selection_label,
                    }),
                )
            }
            StudioAction::SelectEdge {
                body_id,
                edge_index,
                append,
            } => {
                self.select_edge(*body_id, *edge_index, *append)?;
                let edges: Vec<[u64; 2]> = self
                    .scene
                    .selection
                    .selected_edges
                    .iter()
                    .map(|&(bid, eid)| [bid.0, u64::from(eid.index())])
                    .collect();
                (
                    format!("Selected {}", self.selection_label),
                    json!({
                        "body_id": body_id,
                        "edge_index": edge_index,
                        "append": append,
                        "selected_edges": edges,
                        "selection_label": self.selection_label,
                    }),
                )
            }
            StudioAction::ClearSelection => {
                self.clear_selection();
                (
                    "Cleared selection".to_owned(),
                    json!({
                        "selection_label": self.selection_label,
                    }),
                )
            }
            StudioAction::SimSetFixedSupport {
                face_set,
                body_id,
                face_index,
            } => {
                let body_face = match (body_id, face_index) {
                    (Some(b), Some(f)) => Some((*b, *f)),
                    (None, None) => None,
                    _ => {
                        return Err(AppError::Cli(
                            "sim_set_fixed_support requires both body_id and face_index".to_owned(),
                        ));
                    }
                };
                self.sim_set_fixed_support(face_set.as_deref(), body_face)?;
                (
                    format!("Assigned fixed support: {}", self.sim_setup.fixed_set),
                    json!({
                        "fixed_set": self.sim_setup.fixed_set,
                    }),
                )
            }
            StudioAction::SimSetLoad {
                force_n,
                face_set,
                body_id,
                face_index,
            } => {
                let body_face = match (body_id, face_index) {
                    (Some(b), Some(f)) => Some((*b, *f)),
                    (None, None) => None,
                    _ => {
                        return Err(AppError::Cli(
                            "sim_set_load requires both body_id and face_index".to_owned(),
                        ));
                    }
                };
                self.sim_set_load(*force_n, face_set.as_deref(), body_face)?;
                (
                    format!(
                        "Assigned load {:?} N on {}",
                        self.sim_setup.load_force_n, self.sim_setup.load_set
                    ),
                    json!({
                        "load_set": self.sim_setup.load_set,
                        "load_force_n": self.sim_setup.load_force_n,
                    }),
                )
            }
            StudioAction::SketchStart {
                plane,
                offset_mm,
                body_id,
                face_index,
            } => {
                let body_face = match (body_id, face_index) {
                    (Some(b), Some(f)) => Some((*b, *f)),
                    (None, None) => None,
                    _ => {
                        return Err(AppError::Cli(
                            "sketch_start requires both body_id and face_index".to_owned(),
                        ));
                    }
                };
                self.sketch_start_with_offset(plane.as_deref(), *offset_mm, body_face)?;
                let (seg_count, con_count, dof_label) = self.active_sketch.as_ref().map_or(
                    (0, 0, self.sketch_dof_label.clone()),
                    |(sk, _)| {
                        (
                            sk.segments.len(),
                            sk.constraints.len(),
                            self.sketch_dof_label.clone(),
                        )
                    },
                );
                (
                    "Started 2D sketch".to_owned(),
                    json!({
                        "workspace": self.workspace.label(),
                        "plane": plane,
                        "segment_count": seg_count,
                        "constraint_count": con_count,
                        "dof": dof_label,
                    }),
                )
            }
            StudioAction::SketchAddConstraint {
                kind,
                segment_a,
                segment_b,
                point_a,
                point_b,
                value_mm,
            } => {
                let con_count = self.sketch_add_constraint_spec(
                    kind,
                    *segment_a,
                    *segment_b,
                    point_a.as_ref(),
                    point_b.as_ref(),
                    *value_mm,
                )?;
                let seg_count = self
                    .active_sketch
                    .as_ref()
                    .map_or(0, |(sk, _)| sk.segments.len());
                (
                    format!("Added {kind} sketch constraint"),
                    json!({
                        "kind": kind,
                        "segment_count": seg_count,
                        "constraint_count": con_count,
                        "dof": self.sketch_dof_label,
                    }),
                )
            }
            StudioAction::SketchTrim { segment_id, pick } => {
                self.sketch_trim_at(*segment_id, *pick)?;
                let seg_count = self
                    .active_sketch
                    .as_ref()
                    .map_or(0, |(sk, _)| sk.segments.len());
                (
                    format!("Trimmed sketch segment #{segment_id}"),
                    json!({
                        "segment_id": segment_id,
                        "segment_count": seg_count,
                        "dof": self.sketch_dof_label,
                    }),
                )
            }
            StudioAction::SketchOffset {
                segment_ids,
                distance_mm,
            } => {
                let added = self.sketch_offset_segments(segment_ids, *distance_mm)?;
                let seg_count = self
                    .active_sketch
                    .as_ref()
                    .map_or(0, |(sk, _)| sk.segments.len());
                (
                    format!("Offset {added} sketch segments by {distance_mm:.1} mm"),
                    json!({
                        "added_count": added,
                        "segment_count": seg_count,
                        "dof": self.sketch_dof_label,
                    }),
                )
            }
            StudioAction::SketchFillet {
                seg_a,
                seg_b,
                radius_mm,
            } => {
                self.sketch_fillet_corner(*seg_a, *seg_b, *radius_mm)?;
                let seg_count = self
                    .active_sketch
                    .as_ref()
                    .map_or(0, |(sk, _)| sk.segments.len());
                (
                    format!("Filleted sketch corner R{radius_mm:.1} mm"),
                    json!({
                        "segment_count": seg_count,
                        "dof": self.sketch_dof_label,
                    }),
                )
            }
            StudioAction::SketchRegionBoolean { op } => {
                let boundary_segs = self.sketch_region_boolean_op(op)?;
                let seg_count = self
                    .active_sketch
                    .as_ref()
                    .map_or(0, |(sk, _)| sk.segments.len());
                (
                    format!("Applied sketch region boolean `{op}` ({boundary_segs} segs)"),
                    json!({
                        "op": op,
                        "boundary_segments": boundary_segs,
                        "segment_count": seg_count,
                        "dof": self.sketch_dof_label,
                    }),
                )
            }
            StudioAction::SketchFinish { discard } => {
                let profile_count = self.sketch_finish(*discard)?;
                (
                    if *discard {
                        "Discarded active sketch".to_owned()
                    } else {
                        format!("Finished sketch ({profile_count} profiles staged)")
                    },
                    json!({
                        "discarded": discard,
                        "profile_count": profile_count,
                        "workspace": self.workspace.label(),
                    }),
                )
            }
            StudioAction::AssemblyInsert => {
                let fid = self.assembly_insert_part()?;
                (
                    format!("Inserted assembly component (feature #{})", fid.0),
                    json!({
                        "feature_id": fid.0,
                        "body_count": self.bodies.len(),
                    }),
                )
            }
            StudioAction::AssemblyAddMate {
                part_a,
                part_b,
                mate_kind,
                offset_mm,
            } => {
                let data = self.assembly_add_mate_between(
                    part_a.as_deref(),
                    part_b.as_deref(),
                    mate_kind.as_deref(),
                    *offset_mm,
                )?;
                (
                    format!(
                        "Solved assembly mate ({})",
                        mate_kind.as_deref().unwrap_or("coincident")
                    ),
                    data,
                )
            }
            StudioAction::AssemblyCheckInterference => {
                let report = self.assembly_check_interference()?;
                (
                    format!(
                        "Checked assembly interference ({} hits, {} clearance violations)",
                        report.interferences.len(),
                        report.clearance_violations.len()
                    ),
                    json!({
                        "interference_count": report.interferences.len(),
                        "clearance_violation_count": report.clearance_violations.len(),
                        "broad_phase_pairs": report.broad_phase_pairs,
                    }),
                )
            }
            StudioAction::AssemblyStepJoint {
                joint_id,
                target_value,
            } => {
                self.step_kinematic_joint(JointId(*joint_id), *target_value)?;
                (
                    format!("Stepped joint {joint_id} to {target_value:.3}"),
                    json!({
                        "joint_id": joint_id,
                        "target_value": target_value,
                    }),
                )
            }
            StudioAction::DrawingGenerate {
                include_section,
                include_dims,
                show_title_block,
                export_format,
                export_path,
            } => {
                let prev_workspace = self.workspace;
                let view_count = self.rebuild_drawing_sheet(
                    *include_section,
                    include_dims.unwrap_or(true),
                    show_title_block.unwrap_or(true),
                )?;
                if prev_workspace != WorkspaceMode::Drawing {
                    self.set_workspace(WorkspaceMode::Drawing);
                    self.toast = Some((
                        false,
                        format!("Projected {view_count} live HLR drawing views"),
                    ));
                }
                let mut out_data = json!({
                    "view_count": view_count,
                    "workspace": self.workspace.label(),
                });
                if let Some(raw_path) = export_path {
                    let out_path = self.confine_external_output_path(raw_path, actor)?;
                    let fmt = export_format
                        .as_deref()
                        .unwrap_or_else(|| {
                            out_path
                                .extension()
                                .and_then(|e| e.to_str())
                                .unwrap_or("svg")
                        })
                        .trim()
                        .to_ascii_lowercase();
                    let sheet =
                        if let Some(active_cfg) = self.paper_sheets.get(self.active_sheet_index) {
                            if let Some(ref resolved) = active_cfg.resolved_sheet {
                                resolved.clone()
                            } else {
                                crate::document::build_hlr_drawing_sheet_configured(
                                    self.last_eval.as_deref(),
                                    &self.assembly_components,
                                    &self.assembly_instance_transforms,
                                    active_cfg,
                                    &self.doc_title,
                                )?
                            }
                        } else {
                            let eval = self.last_eval.as_ref().ok_or_else(|| {
                                AppError::Render("no evaluated solid for drawing export".to_owned())
                            })?;
                            build_hlr_drawing_sheet_from_eval(eval, &self.doc_title)?
                        };
                    let bytes = match fmt.as_str() {
                        "svg" => export_sheet_svg(&sheet)
                            .map(String::into_bytes)
                            .map_err(|err| AppError::Render(err.to_string()))?,
                        "dxf" => export_sheet_dxf(&sheet)
                            .map(String::into_bytes)
                            .map_err(|err| AppError::Render(err.to_string()))?,
                        "pdf" | "pdf/a-2b" | "pdfa" | "pdfa2b" | "pdf-a-2b" => {
                            export_sheet_pdfa2b(&sheet)
                                .map_err(|err| AppError::Render(err.to_string()))?
                        }
                        other => {
                            return Err(AppError::Cli(format!(
                                "unsupported drawing export_format `{other}` (expected svg, dxf, pdf, or pdf/a-2b)"
                            )));
                        }
                    };
                    if let Some(parent) = out_path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent).map_err(|err| {
                            AppError::Render(format!(
                                "failed to create drawing export directory `{}`: {err}",
                                parent.display()
                            ))
                        })?;
                    }
                    std::fs::write(&out_path, &bytes).map_err(|err| {
                        AppError::Render(format!(
                            "failed to write drawing `{}`: {err}",
                            out_path.display()
                        ))
                    })?;
                    out_data["format"] = json!(fmt);
                    out_data["byte_len"] = json!(bytes.len());
                    out_data["path"] = json!(out_path.display().to_string());
                }
                (
                    format!("Generated 2D drawing ({view_count} views)"),
                    out_data,
                )
            }
            StudioAction::CamGenerate {
                tool_diameter_mm,
                stepdown_mm,
                feed_mm_min,
                output_path,
            } => {
                if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                }
                let confined = match output_path {
                    Some(raw) => Some(self.confine_external_output_path(raw, actor)?),
                    None => None,
                };
                let eval = self.last_eval.as_deref().ok_or_else(|| {
                    AppError::Render(
                        "no evaluated 3D bodies available for CAM generation".to_owned(),
                    )
                })?;
                let data = calibr_axp::compute_cam_for_eval(
                    eval,
                    *tool_diameter_mm,
                    *stepdown_mm,
                    *feed_mm_min,
                    confined.as_deref(),
                )
                .map_err(|err| AppError::Render(err.to_string()))?;
                let ops = data["operation_count"].as_u64().unwrap_or(0);
                let moves = data["move_count"].as_u64().unwrap_or(0);
                let summary = format!("Generated CAM toolpaths ({ops} ops, {moves} moves)");
                self.toast = Some((false, summary.clone()));
                (summary, data)
            }
            StudioAction::SimRunCfd {
                mode,
                inlet_velocity_m_s,
                fluid,
            } => {
                if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                }
                let data = calibr_axp::compute_cfd_for_eval(
                    self.last_eval.as_deref(),
                    mode.as_deref(),
                    *inlet_velocity_m_s,
                    fluid.as_deref(),
                )
                .map_err(|err| AppError::Render(err.to_string()))?;
                let mode_label = data["mode"].as_str().unwrap_or("pipe");
                let summary = format!("CFD simulation complete ({mode_label})");
                self.toast = Some((false, summary.clone()));
                (summary, data)
            }
            StudioAction::SimRunMbd {
                duration_s,
                gravity_m_s2,
            } => {
                if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                }
                let eval = self.last_eval.as_deref().ok_or_else(|| {
                    AppError::Render(
                        "no evaluated 3D bodies available for MBD simulation".to_owned(),
                    )
                })?;
                let joints = calibr_axp::mates_to_mbd_joints(eval, &self.assembly_mates);
                let data = calibr_axp::compute_mbd_for_eval_with_joints(
                    eval,
                    &joints,
                    *duration_s,
                    *gravity_m_s2,
                )
                .map_err(|err| AppError::Render(err.to_string()))?;
                let steps = data["steps"].as_u64().unwrap_or(0);
                let summary = format!("MBD simulation complete ({steps} steps)");
                self.toast = Some((false, summary.clone()));
                (summary, data)
            }
            StudioAction::SimOpenSetup => {
                self.open_sim_setup_inspector();
                (
                    "Opened FEA Simulation Setup".to_owned(),
                    json!({ "inspector": "SimSetup" }),
                )
            }
            StudioAction::SimSetElementOrder { order } => {
                let norm = order.trim().to_ascii_lowercase();
                let elem_order = match norm.as_str() {
                    "tet4" => ElementOrder::Tet4,
                    "tet10" => ElementOrder::Tet10Straight,
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown element order '{other}'; expected tet4 or tet10"
                        )));
                    }
                };
                self.sim_setup.element_order = elem_order;
                self.bump_sketch_revision();
                let order_label = match elem_order {
                    ElementOrder::Tet4 => "Tet4",
                    ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => "Tet10",
                };
                self.toast = Some((false, format!("Mesh element order: {order_label}")));
                (
                    format!("Set FEA element order to {norm}"),
                    json!({ "element_order": norm }),
                )
            }
            StudioAction::SimSetStudyKind { kind } => {
                let norm = kind.trim().to_ascii_lowercase();
                let study = match norm.as_str() {
                    "static" => SimStudyKind::Static,
                    "modal" => SimStudyKind::Modal,
                    "buckling" => SimStudyKind::Buckling,
                    "h_adaptive" => SimStudyKind::HAdaptive,
                    "orthotropic" => SimStudyKind::Orthotropic,
                    "thermo_mech" => SimStudyKind::ThermoMech,
                    "thermal" => SimStudyKind::Thermal,
                    "simp" => SimStudyKind::Simp,
                    "contact" => SimStudyKind::Contact,
                    "bolt_preload" => SimStudyKind::BoltPreload,
                    "elastoplastic" => SimStudyKind::Elastoplastic,
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown FEA study kind '{other}'; expected static, modal, buckling, h_adaptive, orthotropic, thermo_mech, thermal, simp, contact, bolt_preload, or elastoplastic"
                        )));
                    }
                };
                self.sim_setup.study_kind = study;
                self.sim_setup.active_tab = super::SimSetupTab::Setup;
                self.update_sim_overlay_arrows();
                self.bump_sketch_revision();
                (
                    format!("Set FEA study kind to {}", study.label()),
                    json!({ "study_kind": study.label() }),
                )
            }
            StudioAction::SimSetPlotMode { mode } => {
                let norm = mode.trim().to_ascii_lowercase();
                let plot_mode = match norm.as_str() {
                    "von_mises" => FeaPlotMode::VonMises,
                    "displacement" => FeaPlotMode::Displacement,
                    "fos" => FeaPlotMode::FactorOfSafety,
                    "temperature" => FeaPlotMode::Temperature,
                    "density" => FeaPlotMode::Density,
                    "plastic_strain" => FeaPlotMode::PlasticStrain,
                    other => {
                        return Err(AppError::Cli(format!(
                            "unknown FEA plot mode '{other}'; expected von_mises, displacement, fos, temperature, density, or plastic_strain"
                        )));
                    }
                };
                self.sim_setup.plot_mode = plot_mode;
                self.sim_setup.active_tab = super::SimSetupTab::Results;
                self.apply_fea_post_settings();
                self.bump_scene_revision();
                (
                    format!("Set FEA plot mode to {norm}"),
                    json!({ "plot_mode": norm }),
                )
            }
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
                self.sim_setup.reconcile_legacy_sync();
                if self.sim_setup.supports.is_empty() {
                    return Err(AppError::Cli("no supports to remove".to_owned()));
                }
                let pos = if let Some(target_id) = id {
                    self.sim_setup
                        .supports
                        .iter()
                        .position(|s| s.id == *target_id)
                        .ok_or_else(|| AppError::Cli(format!("support id {target_id} not found")))?
                } else {
                    let idx = index.unwrap_or(self.sim_setup.active_support_idx);
                    if idx >= self.sim_setup.supports.len() {
                        return Err(AppError::Cli(format!(
                            "support index {idx} out of range (len={})",
                            self.sim_setup.supports.len()
                        )));
                    }
                    idx
                };
                let removed = self.sim_setup.supports.remove(pos);
                self.sim_setup.sync_items_to_legacy();
                self.update_sim_overlay_arrows();
                self.bump_sketch_revision();
                (
                    format!("Removed support '{}'", removed.name),
                    json!({
                        "removed_id": removed.id,
                        "count": self.sim_setup.supports.len(),
                    }),
                )
            }
            StudioAction::SimSelectSupport { index } => {
                self.sim_setup.reconcile_legacy_sync();
                if *index >= self.sim_setup.supports.len() {
                    return Err(AppError::Cli(format!(
                        "support index {index} out of range (len={})",
                        self.sim_setup.supports.len()
                    )));
                }
                self.sim_setup.active_support_idx = *index;
                self.sim_setup.supports_section_open = true;
                self.sim_setup.expanded_support_id = Some(self.sim_setup.supports[*index].id);
                self.sim_setup.expanded_load_id = None;
                self.inspector = InspectorPanel::SimSetup;
                self.bump_sketch_revision();
                (
                    format!("Selected support index {index}"),
                    json!({ "active_support_idx": index }),
                )
            }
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
                self.sim_setup.reconcile_legacy_sync();
                if self.sim_setup.loads.is_empty() {
                    return Err(AppError::Cli("no loads to remove".to_owned()));
                }
                let pos = if let Some(target_id) = id {
                    self.sim_setup
                        .loads
                        .iter()
                        .position(|l| l.id == *target_id)
                        .ok_or_else(|| AppError::Cli(format!("load id {target_id} not found")))?
                } else {
                    let idx = index.unwrap_or(self.sim_setup.active_load_idx);
                    if idx >= self.sim_setup.loads.len() {
                        return Err(AppError::Cli(format!(
                            "load index {idx} out of range (len={})",
                            self.sim_setup.loads.len()
                        )));
                    }
                    idx
                };
                let removed = self.sim_setup.loads.remove(pos);
                self.sim_setup.sync_items_to_legacy();
                self.update_sim_overlay_arrows();
                self.bump_sketch_revision();
                (
                    format!("Removed load '{}'", removed.name),
                    json!({
                        "removed_id": removed.id,
                        "count": self.sim_setup.loads.len(),
                    }),
                )
            }
            StudioAction::SimSelectLoad { index } => {
                self.sim_setup.reconcile_legacy_sync();
                if *index >= self.sim_setup.loads.len() {
                    return Err(AppError::Cli(format!(
                        "load index {index} out of range (len={})",
                        self.sim_setup.loads.len()
                    )));
                }
                self.sim_setup.active_load_idx = *index;
                self.sim_setup.loads_section_open = true;
                self.sim_setup.expanded_load_id = Some(self.sim_setup.loads[*index].id);
                self.sim_setup.expanded_support_id = None;
                self.inspector = InspectorPanel::SimSetup;
                self.bump_sketch_revision();
                (
                    format!("Selected load index {index}"),
                    json!({ "active_load_idx": index }),
                )
            }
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
            StudioAction::CamOpenSetup => {
                self.open_cam_setup();
                (
                    "Opened CAM Setup".to_owned(),
                    json!({
                        "inspector": "CamSetup",
                        "operation_count": self.cam.operations.len(),
                        "tool_count": self.cam.tools.len(),
                    }),
                )
            }
            StudioAction::CamSimulateStock => {
                self.simulate_cam_stock()?;
                let removed = self
                    .cam
                    .dexel_grid
                    .as_ref()
                    .and_then(|g| g.removed_volume_mm3().ok())
                    .unwrap_or(0.0);
                let passed = self.cam.gouge_report.is_none_or(|g| g.passed);
                (
                    self.cam
                        .status
                        .clone()
                        .unwrap_or_else(|| "Simulated dexel stock".to_owned()),
                    json!({
                        "removed_volume_mm3": removed,
                        "gouge_passed": passed,
                    }),
                )
            }
            StudioAction::CamSetDialect { dialect } => {
                let parsed = crate::cam::parse_post_dialect(dialect)?;
                self.post_process_cam_dialect(parsed)?;
                let lines = self.cam.gcode_summary.as_ref().map_or(0, |s| s.line_count);
                (
                    format!(
                        "Set CAM post dialect to {}",
                        crate::cam::post_dialect_label(parsed)
                    ),
                    json!({
                        "dialect": dialect,
                        "gcode_line_count": lines,
                    }),
                )
            }
            StudioAction::CamToggleOverlay { backplot, stock } => {
                self.cam.show_backplot = backplot.unwrap_or(!self.cam.show_backplot);
                self.cam.show_dexel_preview = stock.unwrap_or(self.cam.show_dexel_preview);
                self.refresh_cam_overlays();
                (
                    format!(
                        "CAM overlays: backplot={}, stock={}",
                        self.cam.show_backplot, self.cam.show_dexel_preview
                    ),
                    json!({
                        "show_backplot": self.cam.show_backplot,
                        "show_dexel_preview": self.cam.show_dexel_preview,
                        "overlay_lines": self.overlay_3d_lines.len(),
                        "overlay_meshes": self.scene.overlay_meshes.len(),
                    }),
                )
            }
            StudioAction::MotionOpenSetup => {
                self.open_motion_setup();
                (
                    "Opened Motion Setup".to_owned(),
                    json!({
                        "inspector": "MotionSetup",
                        "joint_count": self.motion.joints.len(),
                    }),
                )
            }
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
            } => {
                if let Some(d) = duration_s {
                    self.motion.duration_s = *d;
                }
                if let Some(dt) = time_step_s {
                    self.motion.time_step_s = *dt;
                }
                if let Some(g) = gravity_m_s2 {
                    self.motion.gravity_m_s2 = *g;
                }
                self.run_motion_simulation()?;
                let steps = self.motion.result.as_ref().map_or(0, |r| r.steps.len());
                (
                    self.motion
                        .status
                        .clone()
                        .unwrap_or_else(|| "Motion simulation complete".to_owned()),
                    json!({
                        "step_count": steps,
                        "joint_count": self.motion.joints.len(),
                    }),
                )
            }
            StudioAction::MotionScrub { step } => {
                self.motion.playing = false;
                self.scrub_motion_step(*step)?;
                let actual = self.motion.playback_step;
                (
                    format!("Scrubbed Motion timeline to step {actual}"),
                    json!({
                        "playback_step": actual,
                    }),
                )
            }
            StudioAction::MotionReset => {
                self.reset_motion_playback();
                (
                    "Reset Motion timeline to baseline".to_owned(),
                    json!({
                        "playback_step": 0,
                        "playing": false,
                    }),
                )
            }
            StudioAction::MotionTogglePlay => {
                if self.motion.result.is_none() {
                    self.run_motion_simulation()?;
                }
                self.motion.playing = !self.motion.playing;
                (
                    if self.motion.playing {
                        "Motion playback started".to_owned()
                    } else {
                        "Motion playback paused".to_owned()
                    },
                    json!({
                        "playing": self.motion.playing,
                        "playback_step": self.motion.playback_step,
                    }),
                )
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
