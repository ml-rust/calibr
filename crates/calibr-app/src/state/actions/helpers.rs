//! Parsing, target resolution, and path-confinement helpers for [`StudioAction`] dispatch.

use std::path::{Component, PathBuf};

use calibr::view::{ShadingMode, StandardView};
use calibr_axp::ActorKind;
use calibr_ergo::PostureMode;

use super::super::{
    CopilotPlaybookKind, CopilotTab, FeatureBuilderKind, MakerShapeKind, SimTargetRegion,
    StudioState, WorkspaceMode, WorkspaceProfile,
};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::render_studio::RenderQualityPreset;

pub(super) fn parse_ergo_posture(raw: &str) -> Result<PostureMode, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "standing" | "stand" => Ok(PostureMode::Standing),
        "seated" | "sit" | "sitting" => Ok(PostureMode::Seated),
        other => Err(AppError::Render(format!(
            "unknown ergonomic posture '{other}' (expected standing|seated)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_axp_sim_target(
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

pub(super) fn parse_render_quality_preset(raw: &str) -> Result<RenderQualityPreset, AppError> {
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

pub(super) fn parse_workspace_profile(raw: &str) -> Result<WorkspaceProfile, AppError> {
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

pub(super) fn parse_sketch_tool(raw: &str) -> Result<CadIcon, AppError> {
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

pub(super) fn parse_feature_builder_kind(raw: &str) -> Result<FeatureBuilderKind, AppError> {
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

pub(super) fn parse_maker_shape(raw: &str) -> Result<MakerShapeKind, AppError> {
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

pub(super) fn parse_copilot_tab(raw: &str) -> Result<CopilotTab, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "chat" => Ok(CopilotTab::Chat),
        "playbooks" | "playbook" | "library" => Ok(CopilotTab::Playbooks),
        "settings" => Ok(CopilotTab::Settings),
        other => Err(AppError::Cli(format!(
            "unknown assistant tab '{other}'; expected chat, playbooks, or settings"
        ))),
    }
}

pub(in crate::state) fn parse_copilot_playbook(raw: &str) -> Result<CopilotPlaybookKind, AppError> {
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

pub(super) fn canonical_export_format(raw: &str) -> Result<&'static str, AppError> {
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

pub(super) fn parse_standard_view(raw: &str) -> Result<StandardView, AppError> {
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

pub(super) fn parse_shading_mode(raw: &str) -> Result<ShadingMode, AppError> {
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

pub(in crate::state) fn parse_bool_flag(raw: &str) -> Result<bool, AppError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(AppError::Cli(format!(
            "invalid boolean value '{other}'; expected true or false"
        ))),
    }
}

pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

impl StudioState {
    pub(in crate::state) fn confine_external_output_path(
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

    pub(in crate::state) fn confine_workspace_read_path(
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

    pub(in crate::state) fn confine_workspace_write_path(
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
}
