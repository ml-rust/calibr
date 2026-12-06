//! Shared internal geometry, formatting, and layer-grouping helpers.

use std::collections::BTreeMap;

use cadr::nurbs::NurbsCurve2d;

use crate::annotations::DrawingSheet;
use crate::error::DrawError;
use crate::view::{DrawingCurve, DrawingLayer, ViewCurve2d};

#[inline]
pub(crate) fn canon_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn canon_pt2(p: [f64; 2]) -> [f64; 2] {
    [canon_f64(p[0]), canon_f64(p[1])]
}

pub(crate) fn translate_curve(curve: &ViewCurve2d, offset: [f64; 2]) -> ViewCurve2d {
    match curve {
        ViewCurve2d::Line { a, b } => ViewCurve2d::Line {
            a: [canon_f64(a[0] + offset[0]), canon_f64(a[1] + offset[1])],
            b: [canon_f64(b[0] + offset[0]), canon_f64(b[1] + offset[1])],
        },
        ViewCurve2d::Circle { center, radius } => ViewCurve2d::Circle {
            center: [
                canon_f64(center[0] + offset[0]),
                canon_f64(center[1] + offset[1]),
            ],
            radius: *radius,
        },
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => ViewCurve2d::Arc {
            center: [
                canon_f64(center[0] + offset[0]),
                canon_f64(center[1] + offset[1]),
            ],
            radius: *radius,
            start_angle: *start_angle,
            sweep: *sweep,
        },
        ViewCurve2d::Nurbs(nc) => {
            let pts: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| [wu + offset[0] * w, wv + offset[1] * w, w])
                .collect();
            NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), pts)
                .map_or_else(|_| ViewCurve2d::Nurbs(nc.clone()), ViewCurve2d::Nurbs)
        }
    }
}

pub(crate) fn sample_nurbs2d(nc: &NurbsCurve2d) -> Result<Vec<[f64; 2]>, DrawError> {
    let (t0, t1) = nc.domain();
    let n = (nc.control_points().len() * 6).clamp(16, 96);
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let u = if k == n {
            t1
        } else {
            t0 + (k as f64 / n as f64) * (t1 - t0)
        };
        let p = nc
            .eval(u)
            .map_err(|err| DrawError::Export(format!("failed evaluating 2D NURBS curve: {err}")))?;
        pts.push(p);
    }
    Ok(pts)
}

pub(crate) fn group_sheet_curves_by_layer(
    sheet: &DrawingSheet,
    overlay_curves: Vec<DrawingCurve>,
) -> BTreeMap<DrawingLayer, Vec<ViewCurve2d>> {
    let mut by_layer: BTreeMap<DrawingLayer, Vec<ViewCurve2d>> = BTreeMap::new();
    for view in &sheet.views {
        for dc in &view.curves {
            let shifted = translate_curve(&dc.curve, view.origin_sheet_mm);
            by_layer.entry(dc.layer).or_default().push(shifted);
        }
    }
    for dc in overlay_curves {
        by_layer.entry(dc.layer).or_default().push(dc.curve);
    }
    by_layer
}

pub(crate) fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}
