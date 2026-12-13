//! Converts evaluated [`DrawingSheet`] models into viewport [`DrawingSheetRender`] overlays.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use calibr::draw::{
    AssociativeDimension, DimensionKind, DrawingLayer, DrawingSheet, ProjectedView,
    ProjectionStandard, ViewCurve2d,
};
use calibr::view::{DrawingDim2d, DrawingSheetRender, DrawingTitleBlock, DrawingViewRender};

/// Options controlling view normalization and sheet tab bar inset when building a [`DrawingSheetRender`].
#[derive(Debug, Clone, PartialEq)]
pub struct DrawRenderOptions {
    /// Bottom logical-pixel inset reserved for status/sheet tabs (defaults to `54.0`).
    pub bottom_inset_px: f32,
    /// View labels (lowercase or exact match) rendered without enforcing the shared ortho scale.
    pub independent_scale_labels: Vec<String>,
    /// Override normalized `[x0, y0, x1, y1]` boxes keyed by view ID (falls back to sheet coords).
    pub view_rects: BTreeMap<u32, [f32; 4]>,
    /// Revision string displayed in the rendered title block.
    pub revision_code: String,
    /// Sheet pagination string displayed in the rendered title block.
    pub sheet_page: String,
}

impl Default for DrawRenderOptions {
    fn default() -> Self {
        Self {
            bottom_inset_px: 54.0,
            independent_scale_labels: vec!["ISO".to_string(), "DETAIL".to_string()],
            view_rects: BTreeMap::new(),
            revision_code: "A".to_string(),
            sheet_page: "1/1".to_string(),
        }
    }
}

/// Converts a resolved [`DrawingSheet`] into a [`DrawingSheetRender`] suitable for viewport previews.
#[must_use]
pub fn drawing_sheet_to_render(
    sheet: &DrawingSheet,
    options: &DrawRenderOptions,
) -> DrawingSheetRender {
    let [sheet_w, sheet_h] = sheet.size.dimensions_mm();
    let mut views = Vec::with_capacity(sheet.views.len());

    for pv in &sheet.views {
        let rect_norm = options
            .view_rects
            .get(&pv.id)
            .copied()
            .unwrap_or_else(|| normalize_view_rect(pv, sheet_w, sheet_h));

        let use_shared_scale = !options.independent_scale_labels.iter().any(|tag| {
            pv.name
                .to_ascii_uppercase()
                .contains(&tag.to_ascii_uppercase())
        });

        views.push(tessellate_projected_view(
            sheet,
            pv,
            rect_norm,
            use_shared_scale,
        ));
    }

    let title_block = DrawingTitleBlock {
        title: sheet.metadata.title.clone(),
        material: sheet.metadata.material.clone(),
        scale: sheet.metadata.scale_label.clone(),
        units: sheet.metadata.units_label.clone(),
        rev: options.revision_code.clone(),
        sheet: options.sheet_page.clone(),
        third_angle: sheet.projection_standard == ProjectionStandard::AsmeThirdAngle,
    };

    DrawingSheetRender {
        views,
        title_block,
        bottom_inset_px: options.bottom_inset_px,
        bom_table: None,
        sheet_size_label: format!("{:?}", sheet.size),
    }
}

fn tessellate_projected_view(
    sheet: &DrawingSheet,
    pv: &ProjectedView,
    rect_norm: [f32; 4],
    use_shared_scale: bool,
) -> DrawingViewRender {
    let mut visible_segments = Vec::new();
    let mut hidden_segments = Vec::new();
    let mut center_segments = Vec::new();
    let mut hatch_segments = Vec::new();

    for dc in &pv.curves {
        tessellate_view_curve(
            &dc.curve,
            dc.layer,
            &mut visible_segments,
            &mut hidden_segments,
            &mut center_segments,
            &mut hatch_segments,
        );
    }

    let mut dimensions = Vec::new();
    for dim in &sheet.dimensions {
        if dim.primary.view_id == pv.id
            && let Some(dim2d) = map_associative_dim(sheet, pv, dim)
        {
            dimensions.push(dim2d);
        }
    }

    DrawingViewRender {
        label: pv.name.clone(),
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

fn tessellate_view_curve(
    curve: &ViewCurve2d,
    layer: DrawingLayer,
    visible: &mut Vec<([f64; 2], [f64; 2])>,
    hidden: &mut Vec<([f64; 2], [f64; 2])>,
    center: &mut Vec<([f64; 2], [f64; 2])>,
    hatch: &mut Vec<([f64; 2], [f64; 2])>,
) {
    let target = match layer {
        DrawingLayer::Hidden => hidden,
        DrawingLayer::Center => center,
        DrawingLayer::Hatch => hatch,
        DrawingLayer::Visible | DrawingLayer::Border | DrawingLayer::Gdt => visible,
        DrawingLayer::Dim | DrawingLayer::BendUp | DrawingLayer::BendDown | DrawingLayer::Text => {
            return;
        }
    };

    match curve {
        ViewCurve2d::Line { a, b } => target.push((*a, *b)),
        ViewCurve2d::Circle { center: c, radius } => {
            let n = 48usize;
            for i in 0..n {
                let t0 = (i as f64) * TAU / (n as f64);
                let t1 = ((i + 1) as f64) * TAU / (n as f64);
                let p0 = [c[0] + radius * t0.cos(), c[1] + radius * t0.sin()];
                let p1 = [c[0] + radius * t1.cos(), c[1] + radius * t1.sin()];
                target.push((p0, p1));
            }
        }
        ViewCurve2d::Arc {
            center: c,
            radius,
            start_angle,
            sweep,
        } => {
            let n = ((sweep.abs() / TAU) * 48.0).ceil().clamp(6.0, 48.0) as usize;
            for i in 0..n {
                let t0 = start_angle + (*sweep) * (i as f64) / (n as f64);
                let t1 = start_angle + (*sweep) * ((i + 1) as f64) / (n as f64);
                let p0 = [c[0] + radius * t0.cos(), c[1] + radius * t0.sin()];
                let p1 = [c[0] + radius * t1.cos(), c[1] + radius * t1.sin()];
                target.push((p0, p1));
            }
        }
        ViewCurve2d::Nurbs(nurbs) => {
            let n = 32usize;
            let (u0, u1) = nurbs.domain();
            for i in 0..n {
                let t0 = u0 + (u1 - u0) * (i as f64) / (n as f64);
                let t1 = u0 + (u1 - u0) * ((i + 1) as f64) / (n as f64);
                if let (Ok(p0), Ok(p1)) = (nurbs.eval(t0), nurbs.eval(t1)) {
                    target.push((p0, p1));
                }
            }
        }
    }
}

fn map_associative_dim(
    sheet: &DrawingSheet,
    pv: &ProjectedView,
    dim: &AssociativeDimension,
) -> Option<DrawingDim2d> {
    let graphic = sheet.resolved_cache.dims.get(&dim.id)?;
    let dim_pt_mm = pv.sheet_to_local(graphic.label_pos_mm);
    let label = if graphic.text.is_empty() {
        dim.callout_text.clone()
    } else {
        graphic.text.clone()
    };
    let is_leader = matches!(
        dim.kind,
        DimensionKind::Radius | DimensionKind::Diameter | DimensionKind::Angular
    );

    let (a_mm, b_mm) = match graphic.lines.as_slice() {
        [first, .., last] if !is_leader => {
            // `ResolvedDimGraphic` stores [ext_line_1, ext_line_2, dim_line] in sheet coordinates.
            (pv.sheet_to_local(last.0), pv.sheet_to_local(first.0))
        }
        [first, ..] => {
            let pt = pv.sheet_to_local(first.0);
            (pt, pt)
        }
        [] => (dim_pt_mm, dim_pt_mm),
    };

    Some(DrawingDim2d {
        a_mm,
        b_mm,
        dim_pt_mm,
        label,
        is_leader,
    })
}

fn normalize_view_rect(pv: &ProjectedView, sheet_w: f64, sheet_h: f64) -> [f32; 4] {
    let w = sheet_w.max(1.0);
    let h = sheet_h.max(1.0);
    let min_x = pv.origin_sheet_mm[0] + pv.bounds_2d.0[0];
    let min_y = pv.origin_sheet_mm[1] + pv.bounds_2d.0[1];
    let max_x = pv.origin_sheet_mm[0] + pv.bounds_2d.1[0];
    let max_y = pv.origin_sheet_mm[1] + pv.bounds_2d.1[1];

    // Map drafting sheet coordinates (bottom-up Y) to viewport screen rect (top-down Y).
    let nx0 = ((min_x / w) as f32).clamp(0.03, 0.90);
    let nx1 = ((max_x / w) as f32).clamp(nx0 + 0.08, 0.97);
    let ny0 = (1.0 - (max_y / h) as f32).clamp(0.04, 0.88);
    let ny1 = (1.0 - (min_y / h) as f32).clamp(ny0 + 0.08, 0.94);

    [nx0, ny0, nx1, ny1]
}
