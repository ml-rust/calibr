//! Drawing-view tessellation and occlusion helpers plus the A11 drawing sheet scene.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{BrepModel, EdgeId, SolidId, TessellationLod};
use cadr::hlr::HlrConfig;
use calibr::draw::{
    DrawingLayer, HlrFilter, OrthoDirection, ProjectedView, ProjectionStandard, ViewCurve2d,
    ViewSpec, project_view,
};
use calibr::model::BodyId;
use calibr::view::{
    CadScene, DisplayMaterial, DrawingDim2d, DrawingSheetRender, DrawingTitleBlock,
    DrawingViewRender, ProjectionMode, ShadingMode, ThemeMode,
};

use super::ShotSpec;
use super::common::{body_color_rgb, eval_cst, populate_scene};
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{
    BodyTreeRow, FeatureTreeRow, InspectorPanel, ParamRow, StudioState, WorkspaceMode,
    WorkspaceProfile,
};

fn tessellate_drawing_view(
    pv: &ProjectedView,
    label: &str,
    rect_norm: [f32; 4],
    extra_center: Vec<([f64; 2], [f64; 2])>,
    dimensions: Vec<DrawingDim2d>,
    use_shared_scale: bool,
) -> DrawingViewRender {
    let mut visible_segments = Vec::new();
    let mut hidden_segments = Vec::new();
    let mut center_segments = extra_center;

    let mut push_seg = |layer: DrawingLayer, a: [f64; 2], b: [f64; 2]| match layer {
        DrawingLayer::Hidden => hidden_segments.push((a, b)),
        DrawingLayer::Center => center_segments.push((a, b)),
        DrawingLayer::Visible | DrawingLayer::Hatch | DrawingLayer::Border => {
            visible_segments.push((a, b));
        }
        _ => {}
    };

    for dc in &pv.curves {
        match &dc.curve {
            ViewCurve2d::Line { a, b } => push_seg(dc.layer, *a, *b),
            ViewCurve2d::Circle { center, radius } => {
                let n = 48usize;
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
            ViewCurve2d::Nurbs(nurbs) => {
                let n = 24usize;
                let (u0, u1) = nurbs.domain();
                for i in 0..n {
                    let t0 = u0 + (u1 - u0) * (i as f64) / (n as f64);
                    let t1 = u0 + (u1 - u0) * ((i + 1) as f64) / (n as f64);
                    if let (Ok(p0), Ok(p1)) = (nurbs.eval(t0), nurbs.eval(t1)) {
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
        hatch_segments: Vec::new(),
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

fn reclassify_occluded_drawing_view(
    pv: &ProjectedView,
    label: &str,
    rect_norm: [f32; 4],
    model: &BrepModel,
    solid: SolidId,
    use_shared_scale: bool,
) -> DrawingViewRender {
    let mut render = tessellate_drawing_view(
        pv,
        label,
        rect_norm,
        Vec::new(),
        Vec::new(),
        use_shared_scale,
    );
    let Ok(mesh) = model.tessellate_solid(solid, TessellationLod::Fine) else {
        return render;
    };

    // Project all mesh vertices into the view's 2D (u, v) + depth frame.
    let mut proj_pts: Vec<([f64; 2], f64)> = Vec::with_capacity(mesh.welded_positions.len());
    for &p in &mesh.welded_positions {
        let Ok(pd) = pv.projection.project_point(p) else {
            return render;
        };
        proj_pts.push(pd);
    }

    struct ProjectedTri2d {
        a: [f64; 2],
        b: [f64; 2],
        c: [f64; 2],
        da: f64,
        db: f64,
        dc: f64,
        bb: [f64; 4],
    }

    // Collect projected 2D triangles with their 2D AABBs and vertex depths.
    let mut tris: Vec<ProjectedTri2d> = Vec::with_capacity(mesh.welded_triangles.len());
    for &[ia, ib, ic] in &mesh.welded_triangles {
        let (Some(&(pa, da)), Some(&(pb, db)), Some(&(pc, dc))) =
            (proj_pts.get(ia), proj_pts.get(ib), proj_pts.get(ic))
        else {
            continue;
        };
        let area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        if area2.abs() < 1e-8 {
            continue;
        }
        let min_u = pa[0].min(pb[0]).min(pc[0]);
        let max_u = pa[0].max(pb[0]).max(pc[0]);
        let min_v = pa[1].min(pb[1]).min(pc[1]);
        let max_v = pa[1].max(pb[1]).max(pc[1]);
        tris.push(ProjectedTri2d {
            a: pa,
            b: pb,
            c: pc,
            da,
            db,
            dc,
            bb: [min_u, max_u, min_v, max_v],
        });
    }

    // Pre-sample projected (u, v, depth) points for each source B-Rep edge referenced by visible curves.
    let mut edge_samples: BTreeMap<EdgeId, Vec<([f64; 2], f64)>> = BTreeMap::new();
    for dc in &pv.curves {
        if dc.layer == DrawingLayer::Visible
            && let Some(eid) = dc.source_edge
            && !edge_samples.contains_key(&eid)
            && let Some(edge) = model.edges.get(eid)
        {
            let (t0, t1) = edge.t_range;
            let n = 64usize;
            let mut pts = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let t = t0 + (t1 - t0) * (i as f64) / (n as f64);
                let p3 = edge.curve.eval(t);
                if let Ok(pd) = pv.projection.project_point(p3) {
                    pts.push(pd);
                }
            }
            edge_samples.insert(eid, pts);
        }
    }

    let is_occluded = |u: f64, v: f64, edge_depth: f64| -> bool {
        for tri in &tris {
            if u < tri.bb[0] - 1e-5
                || u > tri.bb[1] + 1e-5
                || v < tri.bb[2] - 1e-5
                || v > tri.bb[3] + 1e-5
            {
                continue;
            }
            let (pa, pb, pc) = (tri.a, tri.b, tri.c);
            let denom = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            if denom.abs() < 1e-10 {
                continue;
            }
            let w0 = ((pb[0] - u) * (pc[1] - v) - (pb[1] - v) * (pc[0] - u)) / denom;
            let w1 = ((pc[0] - u) * (pa[1] - v) - (pc[1] - v) * (pa[0] - u)) / denom;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                let tri_depth = w0 * tri.da + w1 * tri.db + w2 * tri.dc;
                if tri_depth < edge_depth - 0.08 {
                    return true;
                }
            }
        }
        false
    };

    let mut new_visible = Vec::new();
    let mut new_hidden = render.hidden_segments;

    for dc in &pv.curves {
        if dc.layer != DrawingLayer::Visible {
            continue;
        }
        let samples = dc.source_edge.and_then(|eid| edge_samples.get(&eid));
        let mut classify_seg = |a: [f64; 2], b: [f64; 2]| {
            let Some(edge_pts) = samples else {
                new_visible.push((a, b));
                return;
            };
            let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
            let sub = ((seg_len / 1.5).ceil() as usize).clamp(1, 8);
            for s in 0..sub {
                let f0 = (s as f64) / (sub as f64);
                let f1 = ((s + 1) as f64) / (sub as f64);
                let p0 = [a[0] + (b[0] - a[0]) * f0, a[1] + (b[1] - a[1]) * f0];
                let p1 = [a[0] + (b[0] - a[0]) * f1, a[1] + (b[1] - a[1]) * f1];
                let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                // Find the closest sampled point along this edge in projected 2D to get its true depth.
                let mut best_d2 = f64::INFINITY;
                let mut best_depth = f64::NEG_INFINITY;
                for &(sp, sd) in edge_pts {
                    let d2 = (sp[0] - mid[0]).powi(2) + (sp[1] - mid[1]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_depth = sd;
                    }
                }
                if best_d2 < 1.0 && is_occluded(mid[0], mid[1], best_depth) {
                    new_hidden.push((p0, p1));
                } else {
                    new_visible.push((p0, p1));
                }
            }
        };

        match &dc.curve {
            ViewCurve2d::Line { a, b } => classify_seg(*a, *b),
            ViewCurve2d::Circle { center, radius } => {
                let n = 48usize;
                for i in 0..n {
                    let t0 = (i as f64) * TAU / (n as f64);
                    let t1 = ((i + 1) as f64) * TAU / (n as f64);
                    let p0 = [center[0] + radius * t0.cos(), center[1] + radius * t0.sin()];
                    let p1 = [center[0] + radius * t1.cos(), center[1] + radius * t1.sin()];
                    classify_seg(p0, p1);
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
                    classify_seg(p0, p1);
                }
            }
            ViewCurve2d::Nurbs(nurbs) => {
                let n = 24usize;
                let (u0, u1) = nurbs.domain();
                for i in 0..n {
                    let t0 = u0 + (u1 - u0) * (i as f64) / (n as f64);
                    let t1 = u0 + (u1 - u0) * ((i + 1) as f64) / (n as f64);
                    if let (Ok(p0), Ok(p1)) = (nurbs.eval(t0), nurbs.eval(t1)) {
                        classify_seg(p0, p1);
                    }
                }
            }
        }
    }

    render.visible_segments = new_visible;
    render.hidden_segments = new_hidden;
    render
}

pub(super) fn shot_a11_light_drawing() -> Result<ShotSpec, AppError> {
    let src = concat!(
        "calibr 1\n",
        "units mm\n",
        "lifecycle in_work\n",
        "param length = 80 mm\n",
        "param width = 60 mm\n",
        "param height = 30 mm\n",
        "body 1 \"Mounting Bracket\"\n",
        "feature 1 extrude \"L-Bracket Profile\" body=1 {\n",
        "    plane = xz\n",
        "    points = [[0 mm, 0 mm], [80 mm, 0 mm], [80 mm, 10 mm], [14 mm, 10 mm], [14 mm, 30 mm], [0 mm, 30 mm]]\n",
        "    distance = width\n",
        "    symmetric = true\n",
        "}\n",
        "feature 2 hole \"Main Bore\" body=1 deps=1 {\n",
        "    entry_point = [14 mm, 0 mm, 20 mm]\n",
        "    direction = -x\n",
        "    diameter = 16 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 3 hole \"Base Mount A\" body=1 deps=2 {\n",
        "    entry_point = [56 mm, -16 mm, 10 mm]\n",
        "    direction = -z\n",
        "    diameter = 8 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 4 hole \"Base Mount B\" body=1 deps=3 {\n",
        "    entry_point = [56 mm, 16 mm, 10 mm]\n",
        "    direction = -z\n",
        "    diameter = 8 mm\n",
        "    depth = through\n",
        "}\n",
        "feature 5 fillet \"Front Corners\" body=1 deps=4 {\n",
        "    radius = 6 mm\n",
        "    edges = near:[80 mm, -30 mm, 5 mm] | [80 mm, 30 mm, 5 mm]\n",
        "    edge_tol = 2 mm\n",
        "}\n",
    );
    let (_doc, eval) = eval_cst(src, None)?;
    let body = eval
        .bodies
        .get(&BodyId(1))
        .ok_or_else(|| AppError::Render("missing drawing bracket body".to_string()))?;

    let hlr_cfg = HlrConfig::default();
    let filter = HlrFilter::default();
    let solids = [body.solid.solid];

    let pv_front = project_view(
        1,
        "FRONT",
        &body.solid.model,
        &solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard: ProjectionStandard::AsmeThirdAngle,
        },
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("front projection failed: {e}")))?;
    let pv_top = project_view(
        2,
        "TOP",
        &body.solid.model,
        &solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard: ProjectionStandard::AsmeThirdAngle,
        },
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("top projection failed: {e}")))?;
    let pv_right = project_view(
        3,
        "RIGHT",
        &body.solid.model,
        &solids,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Right,
            standard: ProjectionStandard::AsmeThirdAngle,
        },
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("right projection failed: {e}")))?;
    let pv_iso = project_view(
        4,
        "ISOMETRIC",
        &body.solid.model,
        &solids,
        ViewSpec::Isometric,
        &filter,
        [0.0, 0.0],
        1.0,
        &hlr_cfg,
    )
    .map_err(|e| AppError::Render(format!("iso projection failed: {e}")))?;

    let (f_min, f_max) = pv_front.bounds_2d;
    let (t_min, t_max) = pv_top.bounds_2d;
    let (r_min, r_max) = pv_right.bounds_2d;

    let front_dims = vec![
        DrawingDim2d {
            a_mm: [f_min[0], f_min[1]],
            b_mm: [f_max[0], f_min[1]],
            dim_pt_mm: [0.5 * (f_min[0] + f_max[0]), f_min[1] - 11.0],
            label: "80.0".to_string(),
            is_leader: false,
        },
        DrawingDim2d {
            a_mm: [f_min[0], f_min[1]],
            b_mm: [f_min[0], f_max[1]],
            dim_pt_mm: [f_min[0] - 13.0, 0.5 * (f_min[1] + f_max[1])],
            label: "30.0".to_string(),
            is_leader: false,
        },
        DrawingDim2d {
            a_mm: [f_max[0], f_min[1]],
            b_mm: [f_max[0], f_min[1] + 10.0],
            dim_pt_mm: [f_max[0] + 11.0, f_min[1] + 5.0],
            label: "10.0".to_string(),
            is_leader: false,
        },
    ];
    let front_centers = vec![
        (
            [f_min[0] - 4.0, f_min[1] + 20.0],
            [f_min[0] + 18.0, f_min[1] + 20.0],
        ),
        (
            [f_min[0] + 56.0, f_min[1] - 3.0],
            [f_min[0] + 56.0, f_min[1] + 13.0],
        ),
    ];

    let top_dims = vec![
        DrawingDim2d {
            a_mm: [t_min[0], t_min[1]],
            b_mm: [t_min[0], t_max[1]],
            dim_pt_mm: [t_min[0] - 13.0, 0.5 * (t_min[1] + t_max[1])],
            label: "60.0".to_string(),
            is_leader: false,
        },
        DrawingDim2d {
            a_mm: [t_max[0] - 1.8, t_max[1] - 1.8],
            b_mm: [t_max[0], t_max[1]],
            dim_pt_mm: [t_max[0] + 10.0, t_max[1] + 6.0],
            label: "R6.0".to_string(),
            is_leader: true,
        },
        DrawingDim2d {
            a_mm: [t_min[0] + 56.0, 0.5 * (t_min[1] + t_max[1]) + 16.0],
            b_mm: [t_min[0] + 56.0, 0.5 * (t_min[1] + t_max[1]) + 16.0],
            dim_pt_mm: [t_max[0] + 10.0, 0.5 * (t_min[1] + t_max[1]) + 16.0],
            label: "2X Ø8.0".to_string(),
            is_leader: true,
        },
    ];
    let t_cy = 0.5 * (t_min[1] + t_max[1]);
    let top_centers = vec![
        ([t_min[0] - 4.0, t_cy], [t_max[0] + 4.0, t_cy]),
        (
            [t_min[0] + 50.0, t_cy + 16.0],
            [t_min[0] + 62.0, t_cy + 16.0],
        ),
        (
            [t_min[0] + 56.0, t_cy + 10.0],
            [t_min[0] + 56.0, t_cy + 22.0],
        ),
        (
            [t_min[0] + 50.0, t_cy - 16.0],
            [t_min[0] + 62.0, t_cy - 16.0],
        ),
        (
            [t_min[0] + 56.0, t_cy - 22.0],
            [t_min[0] + 56.0, t_cy - 10.0],
        ),
    ];

    let r_cx = 0.5 * (r_min[0] + r_max[0]);
    let r_bore_y = r_min[1] + 20.0;
    let right_dims = vec![DrawingDim2d {
        a_mm: [r_cx + 5.6, r_bore_y + 5.6],
        b_mm: [r_cx, r_bore_y],
        dim_pt_mm: [r_max[0] + 10.0, r_max[1] + 5.0],
        label: "Ø16.0".to_string(),
        is_leader: true,
    }];
    let right_centers = vec![
        ([r_cx - 12.0, r_bore_y], [r_cx + 12.0, r_bore_y]),
        ([r_cx, r_bore_y - 12.0], [r_cx, r_bore_y + 12.0]),
    ];

    let drawing_sheet = DrawingSheetRender {
        views: vec![
            tessellate_drawing_view(
                &pv_top,
                "TOP",
                [0.04, 0.05, 0.48, 0.47],
                top_centers,
                top_dims,
                true,
            ),
            tessellate_drawing_view(
                &pv_front,
                "FRONT",
                [0.04, 0.51, 0.48, 0.93],
                front_centers,
                front_dims,
                true,
            ),
            tessellate_drawing_view(
                &pv_right,
                "RIGHT",
                [0.48, 0.51, 0.72, 0.93],
                right_centers,
                right_dims,
                true,
            ),
            reclassify_occluded_drawing_view(
                &pv_iso,
                "ISOMETRIC (REF)",
                [0.56, 0.05, 0.95, 0.48],
                &body.solid.model,
                body.solid.solid,
                false,
            ),
        ],
        title_block: DrawingTitleBlock {
            title: "MOUNTING BRACKET".to_string(),
            material: "6061-T6 AL".to_string(),
            scale: "1:1".to_string(),
            units: "MM".to_string(),
            rev: "A".to_string(),
            sheet: "1/1".to_string(),
            third_angle: true,
        },
        bottom_inset_px: 54.0,
        bom_table: None,
        sheet_size_label: "A3".to_string(),
    };

    let mut mats = BTreeMap::new();
    mats.insert(BodyId(1), DisplayMaterial::aluminum());
    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    populate_scene(&mut scene, &eval, &mats, &BTreeSet::new())?;
    scene.shading = ShadingMode::HiddenLine;
    scene.camera.projection = ProjectionMode::Orthographic;
    scene.show_grid = false;
    scene.show_viewcube = false;
    scene.show_triad = false;
    scene.drawing_sheet = Some(drawing_sheet);

    let state = StudioState {
        doc_title: "mounting_bracket_iso.calibr".to_string(),
        workspace: WorkspaceMode::Drawing,
        active_profile: WorkspaceProfile::Drafting2d,
        nav_preset: WorkspaceProfile::Drafting2d.default_nav_preset(),
        active_tool: Some(CadIcon::Drawing),
        theme: ThemeMode::Light,
        osnap_enabled: true,
        ortho_enabled: true,
        paper_sheets: vec![
            crate::state::DrawingSheetConfig::with_name("Sheet 1 · ISO A3"),
            crate::state::DrawingSheetConfig::with_name("Sheet 2 · Section A-A"),
            crate::state::DrawingSheetConfig::with_name("Sheet 3 · BOM"),
        ],
        active_sheet_index: 0,
        drafting_command_input: "DIM 80.0 mm".to_string(),
        drafting_command_log: vec![
            "VIEW FRONT 1:1".to_string(),
            "VIEW TOP 1:1".to_string(),
            "DIM 80.0 mm".to_string(),
        ],
        features: vec![
            FeatureTreeRow {
                id: 1,
                body_id: Some(1),
                icon: CadIcon::Drawing,
                label: "Front View (1:1)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            },
            FeatureTreeRow {
                id: 2,
                body_id: Some(1),
                icon: CadIcon::Drawing,
                label: "Top View (3rd Angle)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 3,
                body_id: Some(1),
                icon: CadIcon::Drawing,
                label: "Right View (Ø16.0)".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
            FeatureTreeRow {
                id: 4,
                body_id: Some(1),
                icon: CadIcon::Cube,
                label: "Isometric Reference".to_string(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: false,
            },
        ],
        bodies: vec![BodyTreeRow {
            id: 1,
            label: "Mounting Bracket".to_string(),
            is_open_surface: false,
            visible: true,
            color_hex: body_color_rgb(DisplayMaterial::aluminum()),
        }],
        params: vec![
            ParamRow {
                name: "length".to_string(),
                expr: "80 mm".to_string(),
                value: "80.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "width".to_string(),
                expr: "60 mm".to_string(),
                value: "60.000".to_string(),
                error: None,
            },
            ParamRow {
                name: "height".to_string(),
                expr: "30 mm".to_string(),
                value: "30.000".to_string(),
                error: None,
            },
        ],
        inspector: InspectorPanel::Hidden,
        sketch_dof_label: "ISO A3 · Scale 1:1".to_string(),
        selection_label: "4 Views · Third-Angle".to_string(),
        scene,
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "A11_light_drawing",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A11_light_drawing.png",
        description: "Studio Light 2D orthographic multi-view ISO A3 engineering drawing sheet with Front/Top/Right/Iso projected views, hidden lines, centerlines, dimensions, and ISO title block",
        state,
    })
}
