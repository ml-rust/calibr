//! Multi-layer true-arc SVG drawing sheet exporter.

use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

use crate::annotations::{DrawingSheet, SheetText, StyledSheetText, TextAlignment};
use crate::error::DrawError;
use crate::sheet::CtbPlotStyle;
use crate::util::{canon_f64, group_sheet_curves_by_layer, sample_nurbs2d, xml_escape};
use crate::view::{DrawingLayer, ViewCurve2d};

const LAYER_ORDER: [DrawingLayer; 9] = [
    DrawingLayer::Border,
    DrawingLayer::Visible,
    DrawingLayer::Hidden,
    DrawingLayer::Center,
    DrawingLayer::BendUp,
    DrawingLayer::BendDown,
    DrawingLayer::Hatch,
    DrawingLayer::Dim,
    DrawingLayer::Gdt,
];

/// Exports `sheet` as a multi-layer true-arc SVG document using millimeters and CAD-to-SVG Y flip.
pub fn export_sheet_svg(sheet: &DrawingSheet) -> Result<String, DrawError> {
    let [width_mm, height_mm] = sheet.size.dimensions_mm();
    if !width_mm.is_finite() || !height_mm.is_finite() || width_mm <= 0.0 || height_mm <= 0.0 {
        return Err(DrawError::Export(
            "drawing sheet dimensions must be finite and positive".to_string(),
        ));
    }

    let overlay = sheet.collect_sheet_overlay()?;
    let by_layer = group_sheet_curves_by_layer(sheet, overlay.curves);

    let mut out = String::with_capacity(4096);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}mm\" height=\"{}mm\" viewBox=\"0 0 {} {}\">",
        fmt_f64(width_mm),
        fmt_f64(height_mm),
        fmt_f64(width_mm),
        fmt_f64(height_mm),
    );
    let _ = writeln!(
        out,
        "  <rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"#ffffff\" stroke=\"none\"/>",
        fmt_f64(width_mm),
        fmt_f64(height_mm),
    );

    for layer in LAYER_ORDER {
        let _ = writeln!(
            out,
            "  {}",
            layer_open_tag(layer, sheet.plot_style.as_ref())
        );
        if let Some(curves) = by_layer.get(&layer) {
            for curve in curves {
                write_svg_curve(&mut out, curve, height_mm)?;
            }
        }
        out.push_str("  </g>\n");
    }

    let (text_rgb, _) = resolve_svg_layer_style(DrawingLayer::Text, sheet.plot_style.as_ref());
    let _ = writeln!(
        out,
        "  <g id=\"TEXT\" fill=\"#{:02x}{:02x}{:02x}\" stroke=\"none\" font-family=\"monospace, sans-serif\">",
        text_rgb[0], text_rgb[1], text_rgb[2]
    );
    for t in &overlay.texts {
        write_svg_text(&mut out, t, height_mm);
    }
    for t in &overlay.styled_texts {
        write_svg_styled_text(&mut out, t, height_mm);
    }
    out.push_str("  </g>\n");
    out.push_str("</svg>\n");
    Ok(out)
}

fn default_layer_rgb_weight(layer: DrawingLayer) -> ([u8; 3], f64, Option<&'static str>, bool) {
    match layer {
        DrawingLayer::Border => ([0x11, 0x18, 0x27], 0.25, None, false),
        DrawingLayer::Visible => ([0x11, 0x18, 0x27], 0.35, None, true),
        DrawingLayer::Hidden => ([0x4b, 0x55, 0x63], 0.18, Some("3,2"), false),
        DrawingLayer::Center => ([0xdc, 0x26, 0x26], 0.18, Some("6,2,1,2"), false),
        DrawingLayer::BendUp => ([0x25, 0x63, 0xeb], 0.25, Some("4,2"), false),
        DrawingLayer::BendDown => ([0xea, 0x58, 0x0c], 0.25, Some("4,2,1,2"), false),
        DrawingLayer::Hatch => ([0x6b, 0x72, 0x80], 0.15, None, false),
        DrawingLayer::Dim => ([0x03, 0x69, 0xa1], 0.18, None, false),
        DrawingLayer::Gdt => ([0x7c, 0x3a, 0xed], 0.22, None, false),
        DrawingLayer::Text => ([0x11, 0x18, 0x27], 0.20, None, false),
    }
}

fn resolve_svg_layer_style(
    layer: DrawingLayer,
    plot_style: Option<&CtbPlotStyle>,
) -> ([u8; 3], f64) {
    let (default_rgb, default_weight, _, _) = default_layer_rgb_weight(layer);
    if let Some(ctb) = plot_style {
        ctb.resolve_layer(layer, default_rgb, default_weight)
    } else {
        (default_rgb, default_weight)
    }
}

fn layer_open_tag(layer: DrawingLayer, plot_style: Option<&CtbPlotStyle>) -> String {
    let (_, _, dash, round_cap) = default_layer_rgb_weight(layer);
    let (rgb, weight) = resolve_svg_layer_style(layer, plot_style);
    let hex = format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
    let id = layer.as_str();
    if layer == DrawingLayer::Text {
        return format!("<g id=\"{id}\" fill=\"{hex}\" stroke=\"none\">");
    }
    let mut tag = format!(
        "<g id=\"{id}\" fill=\"none\" stroke=\"{hex}\" stroke-width=\"{}\"",
        fmt_f64(weight)
    );
    if round_cap {
        tag.push_str(" stroke-linecap=\"round\"");
    }
    if let Some(d) = dash {
        let _ = write!(tag, " stroke-dasharray=\"{d}\"");
    }
    tag.push('>');
    tag
}

fn write_svg_curve(out: &mut String, curve: &ViewCurve2d, sheet_h: f64) -> Result<(), DrawError> {
    match curve {
        ViewCurve2d::Line { a, b } => {
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"/>",
                fmt_f64(a[0]),
                fmt_f64(sheet_h - a[1]),
                fmt_f64(b[0]),
                fmt_f64(sheet_h - b[1]),
            );
        }
        ViewCurve2d::Circle { center, radius } => {
            let _ = writeln!(
                out,
                "    <circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>",
                fmt_f64(center[0]),
                fmt_f64(sheet_h - center[1]),
                fmt_f64(*radius),
            );
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if (sweep.abs() - TAU).abs() <= 1e-6 {
                let _ = writeln!(
                    out,
                    "    <circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>",
                    fmt_f64(center[0]),
                    fmt_f64(sheet_h - center[1]),
                    fmt_f64(*radius),
                );
                return Ok(());
            }
            if sweep.abs() <= 1e-9 {
                return Ok(());
            }
            let p0 = [
                center[0] + radius * start_angle.cos(),
                center[1] + radius * start_angle.sin(),
            ];
            let end_ang = start_angle + sweep;
            let p1 = [
                center[0] + radius * end_ang.cos(),
                center[1] + radius * end_ang.sin(),
            ];
            let sweep_flag = if *sweep > 0.0 { 0u8 } else { 1u8 };
            let r_str = fmt_f64(*radius);

            if sweep.abs() >= PI - 1e-6 {
                let mid_ang = start_angle + 0.5 * sweep;
                let pm = [
                    center[0] + radius * mid_ang.cos(),
                    center[1] + radius * mid_ang.sin(),
                ];
                let _ = writeln!(
                    out,
                    "    <path d=\"M {} {} A {r_str} {r_str} 0 0 {sweep_flag} {} {} A {r_str} {r_str} 0 0 {sweep_flag} {} {}\"/>",
                    fmt_f64(p0[0]),
                    fmt_f64(sheet_h - p0[1]),
                    fmt_f64(pm[0]),
                    fmt_f64(sheet_h - pm[1]),
                    fmt_f64(p1[0]),
                    fmt_f64(sheet_h - p1[1]),
                );
            } else {
                let _ = writeln!(
                    out,
                    "    <path d=\"M {} {} A {r_str} {r_str} 0 0 {sweep_flag} {} {}\"/>",
                    fmt_f64(p0[0]),
                    fmt_f64(sheet_h - p0[1]),
                    fmt_f64(p1[0]),
                    fmt_f64(sheet_h - p1[1]),
                );
            }
        }
        ViewCurve2d::Nurbs(nc) => {
            let pts = sample_nurbs2d(nc)?;
            if let Some(first) = pts.first() {
                let mut d = format!("M {} {}", fmt_f64(first[0]), fmt_f64(sheet_h - first[1]));
                for p in pts.iter().skip(1) {
                    let _ = write!(d, " L {} {}", fmt_f64(p[0]), fmt_f64(sheet_h - p[1]));
                }
                let _ = writeln!(out, "    <path d=\"{d}\"/>");
            }
        }
    }
    Ok(())
}

fn write_svg_text(out: &mut String, t: &SheetText, sheet_h: f64) {
    let anchor_attr = if t.align_center {
        " text-anchor=\"middle\""
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" font-size=\"{}\"{anchor_attr}>{}</text>",
        fmt_f64(t.pos[0]),
        fmt_f64(sheet_h - t.pos[1]),
        fmt_f64(t.height_mm),
        xml_escape(&t.text),
    );
}

fn write_svg_styled_text(out: &mut String, t: &StyledSheetText, sheet_h: f64) {
    let x = fmt_f64(t.pos[0]);
    let y = fmt_f64(sheet_h - t.pos[1]);
    let anchor_attr = match t.alignment {
        TextAlignment::Left => "",
        TextAlignment::Center => " text-anchor=\"middle\"",
        TextAlignment::Right => " text-anchor=\"end\"",
    };
    let transform_attr = if t.rotation_deg.abs() > 1e-9 {
        format!(
            " transform=\"rotate({} {x} {y})\"",
            fmt_f64(-t.rotation_deg)
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "    <text x=\"{x}\" y=\"{y}\" font-size=\"{}\"{anchor_attr}{transform_attr}>{}</text>",
        fmt_f64(t.height_mm),
        xml_escape(&t.text),
    );
}

fn fmt_f64(x: f64) -> String {
    let c = canon_f64(x);
    let s = format!("{c:.9}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}
