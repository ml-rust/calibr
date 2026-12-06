//! True-arc SVG 2D vector export (`<circle>`, `<path>` with `A`, `Q`, `C`, `L`, `fill-rule="evenodd"`).

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d};
use cadr::nurbs::NurbsCurve2d;

use crate::error::IoError;
use crate::math::{canon_f64, fmt_f64, xml_escape};

/// Configuration options controlling true-arc SVG 2D profile export.
#[derive(Debug, Clone, PartialEq)]
pub struct SvgExportConfig {
    /// CSS stroke color (for example `"#111827"` or `"black"`).
    pub stroke: String,
    /// CSS fill color (for example `"none"` or `"#cbd5e1"`).
    pub fill: String,
    /// Stroke width in millimetres.
    pub stroke_width_mm: f64,
    /// Outer margin added around the profile bounding box in millimetres.
    pub padding_mm: f64,
    /// Flips CAD `+Y` (up) into SVG `+Y` (down) when `true`.
    pub flip_y: bool,
}

impl Default for SvgExportConfig {
    #[inline]
    fn default() -> Self {
        Self {
            stroke: "#111827".to_string(),
            fill: "none".to_string(),
            stroke_width_mm: 0.25,
            padding_mm: 5.0,
            flip_y: true,
        }
    }
}

/// Exports 2D [`Profile2d`] shapes as a true-arc SVG document with `mm` dimensions and `viewBox`.
///
/// Emits exact `<circle>` primitives for full-circle loops and `<path>` elements with `L`, `A`,
/// `Q`/`C`, and `Z` commands using `fill-rule="evenodd"`.
pub fn export_svg_profiles(
    profiles: &[Profile2d],
    cfg: &SvgExportConfig,
) -> Result<String, IoError> {
    if profiles.is_empty() {
        return Err(IoError::InvalidInput(
            "cannot export SVG with zero profiles".to_string(),
        ));
    }
    if !cfg.stroke_width_mm.is_finite() || cfg.stroke_width_mm < 0.0 {
        return Err(IoError::InvalidInput(format!(
            "SVG stroke_width_mm must be finite and non-negative, got {}",
            cfg.stroke_width_mm
        )));
    }
    if !cfg.padding_mm.is_finite() || cfg.padding_mm < 0.0 {
        return Err(IoError::InvalidInput(format!(
            "SVG padding_mm must be finite and non-negative, got {}",
            cfg.padding_mm
        )));
    }

    let mut normalized = Vec::with_capacity(profiles.len());
    let mut bbox = Bbox2d::new();
    for profile in profiles {
        let norm = profile.validate_and_normalize()?;
        expand_loop_bbox(&norm.outer, &mut bbox)?;
        for hole in &norm.holes {
            expand_loop_bbox(hole, &mut bbox)?;
        }
        normalized.push(norm);
    }

    let (min_pt, max_pt) = bbox.finish()?;
    let pad = cfg.padding_mm;
    let vb_x = canon_f64(min_pt[0] - pad);
    let vb_y = if cfg.flip_y {
        canon_f64(-max_pt[1] - pad)
    } else {
        canon_f64(min_pt[1] - pad)
    };
    let width_mm = ((max_pt[0] - min_pt[0]) + 2.0 * pad).max(1e-6);
    let height_mm = ((max_pt[1] - min_pt[1]) + 2.0 * pad).max(1e-6);

    let stroke_esc = xml_escape(if cfg.stroke.trim().is_empty() {
        "none"
    } else {
        cfg.stroke.trim()
    });
    let fill_esc = xml_escape(if cfg.fill.trim().is_empty() {
        "none"
    } else {
        cfg.fill.trim()
    });
    let sw = fmt_f64(cfg.stroke_width_mm);

    let mut out = String::with_capacity(512 + normalized.len() * 512);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}mm\" height=\"{}mm\" viewBox=\"{} {} {} {}\">\n",
        fmt_f64(width_mm),
        fmt_f64(height_mm),
        fmt_f64(vb_x),
        fmt_f64(vb_y),
        fmt_f64(width_mm),
        fmt_f64(height_mm),
    ));

    for profile in &normalized {
        let mut path_data = String::new();
        let mut circles: Vec<([f64; 2], f64, bool)> = Vec::new();

        if let Some((c, r)) = as_single_circle(&profile.outer) {
            circles.push((c, r, false));
        } else {
            append_loop_path(&mut path_data, &profile.outer, cfg.flip_y)?;
        }

        for hole in &profile.holes {
            if let Some((c, r)) = as_single_circle(hole) {
                circles.push((c, r, true));
            } else {
                append_loop_path(&mut path_data, hole, cfg.flip_y)?;
            }
        }

        if !path_data.is_empty() {
            out.push_str(&format!(
                "  <path d=\"{path_data}\" fill=\"{fill_esc}\" fill-rule=\"evenodd\" stroke=\"{stroke_esc}\" stroke-width=\"{sw}\"/>\n"
            ));
        }

        for (center, radius, is_hole) in circles {
            let mapped = map_svg_pt(center, cfg.flip_y);
            let circle_fill = if is_hole { "none" } else { fill_esc.as_str() };
            out.push_str(&format!(
                "  <circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"{circle_fill}\" stroke=\"{stroke_esc}\" stroke-width=\"{sw}\"/>\n",
                fmt_f64(mapped[0]),
                fmt_f64(mapped[1]),
                fmt_f64(radius),
            ));
        }
    }

    out.push_str("</svg>\n");
    Ok(out)
}

#[inline]
fn as_single_circle(lp: &ProfileLoop2d) -> Option<([f64; 2], f64)> {
    if let [ProfileSegment2d::Circle { center, radius, .. }] = lp.segments.as_slice() {
        Some((*center, *radius))
    } else {
        None
    }
}

fn append_loop_path(out: &mut String, lp: &ProfileLoop2d, flip_y: bool) -> Result<(), IoError> {
    let Some(first) = lp.segments.first() else {
        return Err(IoError::InvalidInput(
            "SVG profile loop contains zero segments".to_string(),
        ));
    };
    let p0 = map_svg_pt(first.start_point()?, flip_y);
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(&format!("M {} {}", fmt_f64(p0[0]), fmt_f64(p0[1])));

    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { end, .. } => {
                let ep = map_svg_pt(*end, flip_y);
                out.push_str(&format!(" L {} {}", fmt_f64(ep[0]), fmt_f64(ep[1])));
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                if (sweep.abs() - TAU).abs() <= 1e-9 {
                    let mid_angle = start_angle + 0.5 * sweep;
                    let mid = [
                        center[0] + radius * mid_angle.cos(),
                        center[1] + radius * mid_angle.sin(),
                    ];
                    let end = seg.end_point()?;
                    let m_svg = map_svg_pt(mid, flip_y);
                    let e_svg = map_svg_pt(end, flip_y);
                    let sweep_flag = svg_sweep_flag(*sweep, flip_y);
                    let r_str = fmt_f64(*radius);
                    out.push_str(&format!(
                        " A {r_str} {r_str} 0 0 {sweep_flag} {} {}",
                        fmt_f64(m_svg[0]),
                        fmt_f64(m_svg[1])
                    ));
                    out.push_str(&format!(
                        " A {r_str} {r_str} 0 0 {sweep_flag} {} {}",
                        fmt_f64(e_svg[0]),
                        fmt_f64(e_svg[1])
                    ));
                } else {
                    let ep = map_svg_pt(seg.end_point()?, flip_y);
                    let large_arc = u8::from(sweep.abs() > PI);
                    let sweep_flag = svg_sweep_flag(*sweep, flip_y);
                    let r_str = fmt_f64(*radius);
                    out.push_str(&format!(
                        " A {r_str} {r_str} 0 {large_arc} {sweep_flag} {} {}",
                        fmt_f64(ep[0]),
                        fmt_f64(ep[1])
                    ));
                }
            }
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => {
                let sweep_flag = svg_sweep_flag(if *ccw { TAU } else { -TAU }, flip_y);
                let opposite = map_svg_pt([center[0] - radius, center[1]], flip_y);
                let start = map_svg_pt([center[0] + radius, center[1]], flip_y);
                let r_str = fmt_f64(*radius);
                out.push_str(&format!(
                    " A {r_str} {r_str} 0 0 {sweep_flag} {} {}",
                    fmt_f64(opposite[0]),
                    fmt_f64(opposite[1])
                ));
                out.push_str(&format!(
                    " A {r_str} {r_str} 0 0 {sweep_flag} {} {}",
                    fmt_f64(start[0]),
                    fmt_f64(start[1])
                ));
            }
            ProfileSegment2d::Nurbs(nc) => {
                append_nurbs_svg(out, nc, flip_y)?;
            }
        }
    }

    out.push_str(" Z");
    Ok(())
}

#[inline]
const fn svg_sweep_flag(sweep: f64, flip_y: bool) -> u8 {
    if flip_y {
        if sweep > 0.0 { 0 } else { 1 }
    } else if sweep > 0.0 {
        1
    } else {
        0
    }
}

fn append_nurbs_svg(out: &mut String, nc: &NurbsCurve2d, flip_y: bool) -> Result<(), IoError> {
    let deg = nc.degree();
    if deg == 1 {
        for &[wx, wy, w] in nc.control_points().iter().skip(1) {
            let p = map_svg_pt([wx / w, wy / w], flip_y);
            out.push_str(&format!(" L {} {}", fmt_f64(p[0]), fmt_f64(p[1])));
        }
        return Ok(());
    }

    if (deg == 2 || deg == 3) && is_non_rational(nc) {
        let refined = decompose_to_bezier(nc)?;
        let ctrl = refined.control_points();
        if deg == 2 {
            let spans = (ctrl.len().saturating_sub(1)) / 2;
            for i in 0..spans {
                let c = dehomog(ctrl[2 * i + 1]);
                let e = dehomog(ctrl[2 * i + 2]);
                let cs = map_svg_pt(c, flip_y);
                let es = map_svg_pt(e, flip_y);
                out.push_str(&format!(
                    " Q {} {} {} {}",
                    fmt_f64(cs[0]),
                    fmt_f64(cs[1]),
                    fmt_f64(es[0]),
                    fmt_f64(es[1])
                ));
            }
            return Ok(());
        }
        let spans = (ctrl.len().saturating_sub(1)) / 3;
        for i in 0..spans {
            let c1 = map_svg_pt(dehomog(ctrl[3 * i + 1]), flip_y);
            let c2 = map_svg_pt(dehomog(ctrl[3 * i + 2]), flip_y);
            let e = map_svg_pt(dehomog(ctrl[3 * i + 3]), flip_y);
            out.push_str(&format!(
                " C {} {} {} {} {} {}",
                fmt_f64(c1[0]),
                fmt_f64(c1[1]),
                fmt_f64(c2[0]),
                fmt_f64(c2[1]),
                fmt_f64(e[0]),
                fmt_f64(e[1])
            ));
        }
        return Ok(());
    }

    // Rational or higher-degree NURBS: smooth C1 Hermite cubic Bezier spans per knot interval.
    let (t0, t1) = nc.domain();
    let intervals = unique_knot_intervals(nc.knots(), t0, t1);
    for (ka, kb) in intervals {
        let sub_spans = 8usize;
        let dt = (kb - ka) / (sub_spans as f64);
        for s in 0..sub_spans {
            let ta = (ka + (s as f64) * dt).clamp(t0, t1);
            let tb = if s + 1 == sub_spans {
                kb
            } else {
                ka + ((s + 1) as f64) * dt
            }
            .clamp(t0, t1);
            let d_a = nc.eval_derivatives(ta, 1)?;
            let d_b = nc.eval_derivatives(tb, 1)?;
            let [p0, dp0, ..] = d_a.as_slice() else {
                return Err(IoError::InvalidInput(
                    "missing derivative evaluating NURBS SVG span".to_string(),
                ));
            };
            let [p1, dp1, ..] = d_b.as_slice() else {
                return Err(IoError::InvalidInput(
                    "missing derivative evaluating NURBS SVG span".to_string(),
                ));
            };
            let h = tb - ta;
            let c1 = map_svg_pt(
                [p0[0] + (h / 3.0) * dp0[0], p0[1] + (h / 3.0) * dp0[1]],
                flip_y,
            );
            let c2 = map_svg_pt(
                [p1[0] - (h / 3.0) * dp1[0], p1[1] - (h / 3.0) * dp1[1]],
                flip_y,
            );
            let pe = map_svg_pt(*p1, flip_y);
            out.push_str(&format!(
                " C {} {} {} {} {} {}",
                fmt_f64(c1[0]),
                fmt_f64(c1[1]),
                fmt_f64(c2[0]),
                fmt_f64(c2[1]),
                fmt_f64(pe[0]),
                fmt_f64(pe[1])
            ));
        }
    }
    Ok(())
}

#[inline]
fn dehomog(pt: [f64; 3]) -> [f64; 2] {
    [pt[0] / pt[2], pt[1] / pt[2]]
}

fn is_non_rational(nc: &NurbsCurve2d) -> bool {
    let pts = nc.control_points();
    let Some(&[_, _, w0]) = pts.first() else {
        return true;
    };
    pts.iter()
        .all(|&[_, _, w]| (w - w0).abs() <= 1e-12 * w0.abs().max(1.0))
}

fn decompose_to_bezier(nc: &NurbsCurve2d) -> Result<NurbsCurve2d, IoError> {
    let deg = nc.degree();
    let (u_min, u_max) = nc.domain();
    let mut interior: Vec<(f64, usize)> = Vec::new();
    for &k in nc.knots() {
        if k > u_min + 1e-14 && k < u_max - 1e-14 {
            if let Some((last_u, count)) = interior.last_mut()
                && (*last_u - k).abs() <= 1e-14
            {
                *count += 1;
                continue;
            }
            interior.push((k, 1));
        }
    }
    let mut refined = nc.clone();
    for (u, mult) in interior {
        if mult < deg {
            refined = refined.insert_knot(u, deg - mult)?;
        }
    }
    Ok(refined)
}

fn unique_knot_intervals(knots: &[f64], t0: f64, t1: f64) -> Vec<(f64, f64)> {
    let mut uniq = vec![t0];
    for &k in knots {
        if k > t0 + 1e-14 && k < t1 - 1e-14 {
            if let Some(&prev) = uniq.last()
                && (k - prev).abs() <= 1e-14
            {
                continue;
            }
            uniq.push(k);
        }
    }
    uniq.push(t1);
    uniq.windows(2).map(|w| (w[0], w[1])).collect()
}

#[inline]
fn map_svg_pt(p: [f64; 2], flip_y: bool) -> [f64; 2] {
    if flip_y {
        [canon_f64(p[0]), canon_f64(-p[1])]
    } else {
        [canon_f64(p[0]), canon_f64(p[1])]
    }
}

struct Bbox2d {
    min: [f64; 2],
    max: [f64; 2],
}

impl Bbox2d {
    fn new() -> Self {
        Self {
            min: [f64::INFINITY; 2],
            max: [f64::NEG_INFINITY; 2],
        }
    }

    fn expand(&mut self, p: [f64; 2]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
    }

    fn finish(self) -> Result<([f64; 2], [f64; 2]), IoError> {
        if self.min[0].is_finite()
            && self.min[1].is_finite()
            && self.max[0].is_finite()
            && self.max[1].is_finite()
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
        {
            Ok((self.min, self.max))
        } else {
            Err(IoError::InvalidInput(
                "SVG profiles produced empty or non-finite bounding box".to_string(),
            ))
        }
    }
}

fn expand_loop_bbox(lp: &ProfileLoop2d, bbox: &mut Bbox2d) -> Result<(), IoError> {
    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { start, end } => {
                bbox.expand(*start);
                bbox.expand(*end);
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                bbox.expand([center[0] - radius, center[1] - radius]);
                bbox.expand([center[0] + radius, center[1] + radius]);
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                bbox.expand(seg.start_point()?);
                bbox.expand(seg.end_point()?);
                for cardinal in [0.0, FRAC_PI_2, PI, 3.0 * FRAC_PI_2] {
                    if arc_contains_angle(*start_angle, *sweep, cardinal) {
                        let (s, c) = cardinal.sin_cos();
                        bbox.expand([center[0] + radius * c, center[1] + radius * s]);
                    }
                }
            }
            ProfileSegment2d::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                for (ka, kb) in unique_knot_intervals(nc.knots(), t0, t1) {
                    let steps = 24usize;
                    for k in 0..=steps {
                        let t = if k == steps {
                            kb
                        } else {
                            ka + (kb - ka) * (k as f64) / (steps as f64)
                        }
                        .clamp(t0, t1);
                        bbox.expand(nc.eval(t)?);
                    }
                }
            }
        }
    }
    Ok(())
}

fn arc_contains_angle(start_angle: f64, sweep: f64, theta: f64) -> bool {
    if sweep >= 0.0 {
        let rel = (theta - start_angle).rem_euclid(TAU);
        rel <= sweep + 1e-12
    } else {
        let rel = (start_angle - theta).rem_euclid(TAU);
        rel <= (-sweep) + 1e-12
    }
}
