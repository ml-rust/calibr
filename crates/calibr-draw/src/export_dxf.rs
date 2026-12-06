//! Multi-layer true-arc AC1015 ASCII DXF exporter (`LINE`, `CIRCLE`, `ARC`, `SPLINE`, `TEXT`).

use std::f64::consts::TAU;
use std::fmt::Write as _;

use cadr::nurbs::NurbsCurve2d;

use crate::annotations::{DrawingSheet, SheetText, StyledSheetText, TextAlignment};
use crate::error::DrawError;
use crate::util::canon_f64;
use crate::view::{DrawingLayer, ViewCurve2d};

const ALL_LAYERS: [DrawingLayer; 10] = [
    DrawingLayer::Visible,
    DrawingLayer::Hidden,
    DrawingLayer::Center,
    DrawingLayer::Dim,
    DrawingLayer::Border,
    DrawingLayer::BendUp,
    DrawingLayer::BendDown,
    DrawingLayer::Hatch,
    DrawingLayer::Gdt,
    DrawingLayer::Text,
];

/// Exports `sheet` as an AC1015 ASCII DXF file with `LTYPE`/`LAYER` tables and true-arc
/// `LINE`, `CIRCLE`, `ARC`, `SPLINE`, and `TEXT` entities.
pub fn export_sheet_dxf(sheet: &DrawingSheet) -> Result<String, DrawError> {
    let [width_mm, height_mm] = sheet.size.dimensions_mm();
    if !width_mm.is_finite() || !height_mm.is_finite() || width_mm <= 0.0 || height_mm <= 0.0 {
        return Err(DrawError::Export(
            "drawing sheet dimensions must be finite and positive".to_string(),
        ));
    }

    let overlay = sheet.collect_sheet_overlay()?;
    let mut out = String::with_capacity(8192);

    out.push_str("0\nSECTION\n2\nHEADER\n");
    out.push_str("9\n$ACADVER\n1\nAC1015\n");
    out.push_str("9\n$INSUNITS\n70\n4\n");
    out.push_str("9\n$MEASUREMENT\n70\n1\n");
    out.push_str("9\n$LIMMIN\n10\n0.0\n20\n0.0\n");
    let _ = writeln!(
        out,
        "9\n$LIMMAX\n10\n{}\n20\n{}",
        fmt_f64(width_mm),
        fmt_f64(height_mm)
    );
    out.push_str("0\nENDSEC\n");

    out.push_str("0\nSECTION\n2\nTABLES\n");
    out.push_str("0\nTABLE\n2\nLTYPE\n70\n3\n");
    out.push_str("0\nLTYPE\n2\nCONTINUOUS\n70\n0\n3\nSolid line\n72\n65\n73\n0\n40\n0.0\n");
    out.push_str(
        "0\nLTYPE\n2\nDASHED\n70\n0\n3\nDashed __ __\n72\n65\n73\n2\n40\n5.0\n49\n3.0\n49\n-2.0\n",
    );
    out.push_str(
        "0\nLTYPE\n2\nCENTER\n70\n0\n3\nCenter ____ _ ____\n72\n65\n73\n4\n40\n11.0\n49\n6.0\n49\n-2.0\n49\n1.0\n49\n-2.0\n",
    );
    out.push_str("0\nENDTAB\n");

    let _ = writeln!(out, "0\nTABLE\n2\nLAYER\n70\n{}", ALL_LAYERS.len());
    for layer in ALL_LAYERS {
        let (aci, ltype) = layer_style(layer);
        let _ = writeln!(
            out,
            "0\nLAYER\n2\n{}\n70\n0\n62\n{aci}\n6\n{ltype}",
            layer.as_str()
        );
    }
    out.push_str("0\nENDTAB\n0\nENDSEC\n");

    out.push_str("0\nSECTION\n2\nENTITIES\n");
    for view in &sheet.views {
        for dc in &view.curves {
            write_dxf_curve(&mut out, dc.layer.as_str(), &dc.curve, view.origin_sheet_mm)?;
        }
    }
    for dc in &overlay.curves {
        write_dxf_curve(&mut out, dc.layer.as_str(), &dc.curve, [0.0, 0.0])?;
    }
    for text in &overlay.texts {
        write_dxf_text(&mut out, text);
    }
    for text in &overlay.styled_texts {
        write_dxf_styled_text(&mut out, text);
    }

    out.push_str("0\nENDSEC\n0\nEOF\n");
    Ok(out)
}

#[inline]
const fn layer_style(layer: DrawingLayer) -> (u16, &'static str) {
    match layer {
        DrawingLayer::Visible => (7, "CONTINUOUS"),
        DrawingLayer::Hidden => (8, "DASHED"),
        DrawingLayer::Center => (1, "CENTER"),
        DrawingLayer::Dim => (4, "CONTINUOUS"),
        DrawingLayer::Border => (7, "CONTINUOUS"),
        DrawingLayer::BendUp => (5, "DASHED"),
        DrawingLayer::BendDown => (30, "CENTER"),
        DrawingLayer::Hatch => (9, "CONTINUOUS"),
        DrawingLayer::Gdt => (6, "CONTINUOUS"),
        DrawingLayer::Text => (7, "CONTINUOUS"),
    }
}

fn write_dxf_curve(
    out: &mut String,
    layer: &str,
    curve: &ViewCurve2d,
    offset: [f64; 2],
) -> Result<(), DrawError> {
    match curve {
        ViewCurve2d::Line { a, b } => {
            let x0 = fmt_f64(a[0] + offset[0]);
            let y0 = fmt_f64(a[1] + offset[1]);
            let x1 = fmt_f64(b[0] + offset[0]);
            let y1 = fmt_f64(b[1] + offset[1]);
            let _ = writeln!(
                out,
                "0\nLINE\n8\n{layer}\n10\n{x0}\n20\n{y0}\n30\n0.0\n11\n{x1}\n21\n{y1}\n31\n0.0"
            );
        }
        ViewCurve2d::Circle { center, radius } => {
            write_dxf_circle(
                out,
                layer,
                [center[0] + offset[0], center[1] + offset[1]],
                *radius,
            );
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if (sweep.abs() - TAU).abs() <= 1e-6 {
                write_dxf_circle(
                    out,
                    layer,
                    [center[0] + offset[0], center[1] + offset[1]],
                    *radius,
                );
                return Ok(());
            }
            if sweep.abs() <= 1e-9 {
                return Ok(());
            }
            // DXF ARC always sweeps counter-clockwise from code 50 (start deg) to 51 (end deg).
            let (a_start, a_end) = if *sweep >= 0.0 {
                (*start_angle, *start_angle + *sweep)
            } else {
                (*start_angle + *sweep, *start_angle)
            };
            let deg_start = normalize_deg(a_start.to_degrees());
            let deg_end = normalize_deg(a_end.to_degrees());
            let _ = writeln!(
                out,
                "0\nARC\n8\n{layer}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}\n50\n{}\n51\n{}",
                fmt_f64(center[0] + offset[0]),
                fmt_f64(center[1] + offset[1]),
                fmt_f64(*radius),
                fmt_f64(deg_start),
                fmt_f64(deg_end),
            );
        }
        ViewCurve2d::Nurbs(nc) => {
            write_dxf_spline(out, layer, nc, offset)?;
        }
    }
    Ok(())
}

fn write_dxf_circle(out: &mut String, layer: &str, center: [f64; 2], radius: f64) {
    let _ = writeln!(
        out,
        "0\nCIRCLE\n8\n{layer}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}",
        fmt_f64(center[0]),
        fmt_f64(center[1]),
        fmt_f64(radius),
    );
}

fn write_dxf_spline(
    out: &mut String,
    layer: &str,
    nc: &NurbsCurve2d,
    offset: [f64; 2],
) -> Result<(), DrawError> {
    let ctrl_h = nc.control_points();
    let knots = nc.knots();
    let is_rational = ctrl_h.iter().any(|&[_, _, w]| (w - 1.0).abs() > 1e-12);
    let flags = 8u32 | if is_rational { 4u32 } else { 0u32 };

    let _ = writeln!(
        out,
        "0\nSPLINE\n8\n{layer}\n70\n{flags}\n71\n{}\n72\n{}\n73\n{}\n74\n0",
        nc.degree(),
        knots.len(),
        ctrl_h.len(),
    );
    for &k in knots {
        let _ = writeln!(out, "40\n{}", fmt_f64(k));
    }
    if is_rational {
        for &[_, _, w] in ctrl_h {
            let _ = writeln!(out, "41\n{}", fmt_f64(w));
        }
    }
    for &[wx, wy, w] in ctrl_h {
        if !w.is_finite() || w <= 0.0 {
            return Err(DrawError::Export(
                "NURBS spline control point has non-positive weight".to_string(),
            ));
        }
        let _ = writeln!(
            out,
            "10\n{}\n20\n{}\n30\n0.0",
            fmt_f64(wx / w + offset[0]),
            fmt_f64(wy / w + offset[1]),
        );
    }
    Ok(())
}

fn write_dxf_text(out: &mut String, text: &SheetText) {
    let clean = sanitize_dxf_text(&text.text);
    if clean.is_empty() {
        return;
    }
    let char_count = clean.chars().count() as f64;
    let x = if text.align_center {
        text.pos[0] - 0.5 * char_count * 0.6 * text.height_mm
    } else {
        text.pos[0]
    };
    let _ = writeln!(
        out,
        "0\nTEXT\n8\n{}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}\n1\n{clean}",
        text.layer.as_str(),
        fmt_f64(x),
        fmt_f64(text.pos[1]),
        fmt_f64(text.height_mm),
    );
}

fn write_dxf_styled_text(out: &mut String, text: &StyledSheetText) {
    let clean = sanitize_dxf_text(&text.text);
    if clean.is_empty() {
        return;
    }
    let char_count = clean.chars().count() as f64;
    let w = char_count * 0.6 * text.height_mm;
    let dx = match text.alignment {
        TextAlignment::Left => 0.0,
        TextAlignment::Center => -0.5 * w,
        TextAlignment::Right => -w,
    };
    let (sin_r, cos_r) = text.rotation_deg.to_radians().sin_cos();
    let x = text.pos[0] + dx * cos_r;
    let y = text.pos[1] + dx * sin_r;
    let _ = writeln!(
        out,
        "0\nTEXT\n8\n{}\n10\n{}\n20\n{}\n30\n0.0\n40\n{}\n50\n{}\n1\n{clean}",
        text.layer.as_str(),
        fmt_f64(x),
        fmt_f64(y),
        fmt_f64(text.height_mm),
        fmt_f64(text.rotation_deg),
    );
}

fn sanitize_dxf_text(raw: &str) -> String {
    raw.chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

fn normalize_deg(deg: f64) -> f64 {
    let wrapped = deg.rem_euclid(360.0);
    if wrapped >= 360.0 - 1e-13 || wrapped.abs() < 1e-13 {
        0.0
    } else {
        canon_f64(wrapped)
    }
}

fn fmt_f64(x: f64) -> String {
    let c = canon_f64(x);
    let s = format!("{c:.9}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0.0".to_string()
    } else if !trimmed.contains('.') {
        format!("{trimmed}.0")
    } else {
        trimmed.to_string()
    }
}
