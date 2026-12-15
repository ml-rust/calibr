//! 4-view HLR projection and ISO A3 engineering drawing sheet construction.

use std::f64::consts::TAU;

use cadr::brep::{BrepModel, SolidId};
use cadr::hlr::HlrConfig;
use calibr_draw::{
    DrawingLayer, HlrFilter, OrthoDirection, ProjectedView, ProjectionStandard, ViewCurve2d,
    ViewSpec, project_view,
};
use calibr_features::PartEvaluation;
use calibr_model::CstDocument;
use calibr_step::StepBodyKind;
use calibr_view::{
    CadScene, DrawingDim2d, DrawingSheetRender, DrawingTitleBlock, DrawingViewRender,
};

use crate::error::StudioCoreError;
use crate::session::build_combined_brep;
use crate::session_fea::resolve_document_material;

/// Projects Front, Top, Right, and Isometric HLR views of the active model into an ISO A3
/// [`DrawingSheetRender`] with overall orthogonal dimensions and title block metadata.
///
/// # Errors
///
/// Returns [`StudioCoreError`] if no bodies exist or analytic HLR projection fails.
pub(crate) fn build_iso_a3_drawing_sheet(
    doc: &CstDocument,
    eval: &PartEvaluation,
    scene: &CadScene,
    model_title: &str,
) -> Result<DrawingSheetRender, StudioCoreError> {
    let (merged, step_bodies) = build_combined_brep(eval, scene)?;
    let mut solids: Vec<SolidId> = step_bodies
        .iter()
        .filter_map(|sb| match sb.kind {
            StepBodyKind::ClosedSolid(sid) => Some(sid),
            StepBodyKind::OpenSurface(_) => None,
        })
        .collect();
    if solids.is_empty() {
        solids = merged.solids.iter().map(|(sid, _)| sid).collect();
    }
    if solids.is_empty() {
        return Err(StudioCoreError::EmptyScene);
    }

    let hlr_cfg = HlrConfig::default();
    let filter = HlrFilter::default();
    let standard = ProjectionStandard::AsmeThirdAngle;

    let pv_front = project_ortho(
        1,
        "FRONT",
        &merged,
        &solids,
        OrthoDirection::Front,
        standard,
        &filter,
        &hlr_cfg,
    )?;
    let pv_top = project_ortho(
        2,
        "TOP",
        &merged,
        &solids,
        OrthoDirection::Top,
        standard,
        &filter,
        &hlr_cfg,
    )?;
    let pv_right = project_ortho(
        3,
        "RIGHT",
        &merged,
        &solids,
        OrthoDirection::Right,
        standard,
        &filter,
        &hlr_cfg,
    )?;
    let pv_iso = project_view(
        4,
        "ISOMETRIC",
        &merged,
        &solids,
        ViewSpec::Isometric,
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )?;

    let (f_min, f_max) = pv_front.bounds_2d;
    let (t_min, t_max) = pv_top.bounds_2d;
    let f_w = (f_max[0] - f_min[0]).abs();
    let f_h = (f_max[1] - f_min[1]).abs();
    let t_d = (t_max[1] - t_min[1]).abs();

    let mut front_dims = Vec::new();
    if f_w > 0.1 {
        let off_y = (f_h * 0.22).clamp(6.0, 16.0);
        front_dims.push(DrawingDim2d {
            a_mm: [f_min[0], f_min[1]],
            b_mm: [f_max[0], f_min[1]],
            dim_pt_mm: [0.5 * (f_min[0] + f_max[0]), f_min[1] - off_y],
            label: format!("{f_w:.1}"),
            is_leader: false,
        });
    }
    if f_h > 0.1 {
        let off_x = (f_w * 0.16).clamp(6.0, 16.0);
        front_dims.push(DrawingDim2d {
            a_mm: [f_min[0], f_min[1]],
            b_mm: [f_min[0], f_max[1]],
            dim_pt_mm: [f_min[0] - off_x, 0.5 * (f_min[1] + f_max[1])],
            label: format!("{f_h:.1}"),
            is_leader: false,
        });
    }

    let mut top_dims = Vec::new();
    if t_d > 0.1 {
        let off_x = (f_w * 0.16).clamp(6.0, 16.0);
        top_dims.push(DrawingDim2d {
            a_mm: [t_min[0], t_min[1]],
            b_mm: [t_min[0], t_max[1]],
            dim_pt_mm: [t_min[0] - off_x, 0.5 * (t_min[1] + t_max[1])],
            label: format!("{t_d:.1}"),
            is_leader: false,
        });
    }

    let max_span = f_w.max(f_h).max(t_d);
    let scale_label = if max_span > 180.0 {
        "1:2"
    } else if max_span < 25.0 {
        "2:1"
    } else {
        "1:1"
    };
    let (material_name, _, _) = resolve_document_material(doc);
    let units_label = doc.header().units.to_string().to_ascii_uppercase();
    let title_label = if model_title.trim().is_empty() {
        "CALIBR PART".to_string()
    } else {
        model_title.trim().to_ascii_uppercase()
    };

    Ok(DrawingSheetRender {
        views: vec![
            tessellate_projected_view(&pv_top, "TOP", [0.04, 0.05, 0.48, 0.47], top_dims, true),
            tessellate_projected_view(
                &pv_front,
                "FRONT",
                [0.04, 0.51, 0.48, 0.93],
                front_dims,
                true,
            ),
            tessellate_projected_view(
                &pv_right,
                "RIGHT",
                [0.48, 0.51, 0.72, 0.93],
                Vec::new(),
                true,
            ),
            tessellate_projected_view(
                &pv_iso,
                "ISOMETRIC",
                [0.52, 0.05, 0.88, 0.47],
                Vec::new(),
                false,
            ),
        ],
        title_block: DrawingTitleBlock {
            title: title_label,
            material: material_name.to_ascii_uppercase(),
            scale: scale_label.to_string(),
            units: units_label,
            rev: "A".to_string(),
            sheet: "1/1".to_string(),
            third_angle: true,
        },
        bottom_inset_px: 12.0,
        bom_table: None,
        sheet_size_label: "A3".to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
fn project_ortho(
    id: u32,
    name: &str,
    model: &BrepModel,
    solids: &[SolidId],
    dir: OrthoDirection,
    standard: ProjectionStandard,
    filter: &HlrFilter,
    hlr_cfg: &HlrConfig,
) -> Result<ProjectedView, StudioCoreError> {
    Ok(project_view(
        id,
        name,
        model,
        solids,
        ViewSpec::Orthographic { dir, standard },
        filter,
        [0.0, 0.0],
        1.0,
        hlr_cfg,
    )?)
}

fn tessellate_projected_view(
    pv: &ProjectedView,
    label: &str,
    rect_norm: [f32; 4],
    dimensions: Vec<DrawingDim2d>,
    use_shared_scale: bool,
) -> DrawingViewRender {
    let mut visible_segments = Vec::new();
    let mut hidden_segments = Vec::new();
    let mut center_segments = Vec::new();
    let mut hatch_segments = Vec::new();

    let mut push_seg = |layer: DrawingLayer, a: [f64; 2], b: [f64; 2]| match layer {
        DrawingLayer::Hidden => hidden_segments.push((a, b)),
        DrawingLayer::Center => center_segments.push((a, b)),
        DrawingLayer::Hatch => hatch_segments.push((a, b)),
        DrawingLayer::Visible | DrawingLayer::Border => visible_segments.push((a, b)),
        _ => {}
    };

    for dc in &pv.curves {
        match &dc.curve {
            ViewCurve2d::Line { a, b } => push_seg(dc.layer, *a, *b),
            ViewCurve2d::Circle { center, radius } => {
                let n = 48_usize;
                for i in 0..n {
                    let t0 = (i as f64) * TAU / (n as f64);
                    let t1 = ((i + 1) as f64) * TAU / (n as f64);
                    let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
                    let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
                    push_seg(dc.layer, p0, p1);
                }
            }
            ViewCurve2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let n = ((sweep.abs() / TAU) * 48.0).ceil().clamp(6.0, 48.0) as usize;
                for i in 0..n {
                    let t0 = start_angle + (*sweep) * (i as f64) / (n as f64);
                    let t1 = start_angle + (*sweep) * ((i + 1) as f64) / (n as f64);
                    let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
                    let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
                    push_seg(dc.layer, p0, p1);
                }
            }
            ViewCurve2d::Nurbs(curve) => {
                let (u0, u1) = curve.domain();
                let n = 24_usize;
                for i in 0..n {
                    let a = u0 + (u1 - u0) * (i as f64) / (n as f64);
                    let b = u0 + (u1 - u0) * ((i + 1) as f64) / (n as f64);
                    if let (Ok(p0), Ok(p1)) = (curve.eval(a), curve.eval(b)) {
                        push_seg(dc.layer, p0, p1);
                    }
                }
            }
        }
    }

    DrawingViewRender {
        label: label.to_string(),
        rect_norm,
        visible_segments,
        hidden_segments,
        center_segments,
        hatch_segments,
        bounds_mm: pv.bounds_2d,
        dimensions,
        section_markers: Vec::new(),
        detail_markers: Vec::new(),
        gdt_frames: Vec::new(),
        datum_tags: Vec::new(),
        balloons: Vec::new(),
        use_shared_scale,
    }
}
