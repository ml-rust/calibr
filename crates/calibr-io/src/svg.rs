//! True-arc SVG 2D vector export (`<circle>`, `<path>` with `A`, `Q`, `C`, `L`, `fill-rule="evenodd"`).

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d};
use cadr::nurbs::NurbsCurve2d;

use crate::dxf::build_nested_profiles;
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

const SVG_PT_TOL: f64 = 1e-9;

/// Imports closed 2D [`Profile2d`] shapes from an SVG document.
///
/// Parses `<path d="...">` (`M`/`m`, `L`/`l`, `H`/`h`, `V`/`v`, `C`/`c`, `S`/`s`, `Q`/`q`,
/// `T`/`t`, `A`/`a`, `Z`/`z`), `<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, and `<polyline>`
/// elements into normalized closed loops ready for 3D extrusion or revolve.
pub fn import_svg_profiles(svg_text: &str) -> Result<Vec<Profile2d>, IoError> {
    let tags = parse_svg_tags(svg_text);
    let mut loops: Vec<ProfileLoop2d> = Vec::new();

    for tag in tags {
        match tag.name.as_str() {
            "rect" => {
                if let Some(lp) = decode_svg_rect(&tag.attrs)? {
                    loops.push(lp);
                }
            }
            "circle" => {
                if let Some(lp) = decode_svg_circle(&tag.attrs)? {
                    loops.push(lp);
                }
            }
            "ellipse" => {
                if let Some(lp) = decode_svg_ellipse(&tag.attrs)? {
                    loops.push(lp);
                }
            }
            "polygon" | "polyline" => {
                if let Some(pts_str) = tag.attr("points")
                    && let Some(lp) = decode_svg_poly(pts_str)?
                {
                    loops.push(lp);
                }
            }
            "path" => {
                if let Some(d_str) = tag.attr("d") {
                    let path_loops = decode_svg_path(d_str)?;
                    loops.extend(path_loops);
                }
            }
            _ => {}
        }
    }

    if loops.is_empty() {
        return Ok(Vec::new());
    }
    build_nested_profiles(loops)
}

struct SvgTag {
    name: String,
    attrs: Vec<(String, String)>,
}

impl SvgTag {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }
}

fn parse_svg_tags(input: &str) -> Vec<SvgTag> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut tags = Vec::new();

    while i < n {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        if i + 4 <= n && &bytes[i..i + 4] == b"<!--" {
            i += 4;
            while i + 3 <= n && &bytes[i..i + 3] != b"-->" {
                i += 1;
            }
            i = (i + 3).min(n);
            continue;
        }
        i += 1;
        if i >= n || bytes[i] == b'/' || bytes[i] == b'?' || bytes[i] == b'!' {
            while i < n && bytes[i] != b'>' {
                i += 1;
            }
            i = (i + 1).min(n);
            continue;
        }

        let name_start = i;
        while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/' {
            i += 1;
        }
        let raw_name = &input[name_start..i];
        let name = raw_name
            .rsplit(':')
            .next()
            .unwrap_or(raw_name)
            .to_ascii_lowercase();

        let mut attrs = Vec::new();
        while i < n {
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= n || bytes[i] == b'>' {
                i = (i + 1).min(n);
                break;
            }
            if bytes[i] == b'/' {
                i += 1;
                if i < n && bytes[i] == b'>' {
                    i += 1;
                }
                break;
            }
            let k_start = i;
            while i < n
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'='
                && bytes[i] != b'>'
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let key = input[k_start..i].to_ascii_lowercase();
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < n && bytes[i] == b'=' {
                i += 1;
                while i < n && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i < n && (bytes[i] == b'"' || bytes[i] == b'\'') {
                    let quote = bytes[i];
                    i += 1;
                    let v_start = i;
                    while i < n && bytes[i] != quote {
                        i += 1;
                    }
                    let val = input[v_start..i].to_string();
                    if i < n {
                        i += 1;
                    }
                    attrs.push((key, val));
                } else {
                    let v_start = i;
                    while i < n
                        && !bytes[i].is_ascii_whitespace()
                        && bytes[i] != b'>'
                        && bytes[i] != b'/'
                    {
                        i += 1;
                    }
                    attrs.push((key, input[v_start..i].to_string()));
                }
            }
        }
        tags.push(SvgTag { name, attrs });
    }
    tags
}

fn parse_svg_len(raw: &str, label: &str) -> Result<f64, IoError> {
    let s = raw.trim();
    let numeric = s
        .trim_end_matches("mm")
        .trim_end_matches("px")
        .trim_end_matches("pt")
        .trim_end_matches("cm")
        .trim_end_matches("in")
        .trim();
    let v: f64 = numeric.parse().map_err(|_| IoError::Parse {
        format: "SVG".to_string(),
        message: format!("invalid {label} length '{raw}'"),
    })?;
    if !v.is_finite() {
        return Err(IoError::Parse {
            format: "SVG".to_string(),
            message: format!("non-finite {label} length"),
        });
    }
    Ok(canon_f64(v))
}

fn get_opt_len(attrs: &[(String, String)], key: &str, default: f64) -> Result<f64, IoError> {
    if let Some((_, val)) = attrs.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
        parse_svg_len(val, key)
    } else {
        Ok(default)
    }
}

fn decode_svg_rect(attrs: &[(String, String)]) -> Result<Option<ProfileLoop2d>, IoError> {
    let x = get_opt_len(attrs, "x", 0.0)?;
    let y = get_opt_len(attrs, "y", 0.0)?;
    let w = get_opt_len(attrs, "width", 0.0)?;
    let h = get_opt_len(attrs, "height", 0.0)?;
    if w <= SVG_PT_TOL || h <= SVG_PT_TOL {
        return Ok(None);
    }
    let rx_raw = get_opt_len(attrs, "rx", 0.0)?;
    let ry_raw = get_opt_len(attrs, "ry", 0.0)?;
    let (mut rx, mut ry) = match (rx_raw > 0.0, ry_raw > 0.0) {
        (true, true) => (rx_raw, ry_raw),
        (true, false) => (rx_raw, rx_raw),
        (false, true) => (ry_raw, ry_raw),
        (false, false) => (0.0, 0.0),
    };
    rx = rx.min(0.5 * w);
    ry = ry.min(0.5 * h);

    if rx <= SVG_PT_TOL || ry <= SVG_PT_TOL {
        let segs = vec![
            ProfileSegment2d::Line {
                start: [x, y],
                end: [x + w, y],
            },
            ProfileSegment2d::Line {
                start: [x + w, y],
                end: [x + w, y + h],
            },
            ProfileSegment2d::Line {
                start: [x + w, y + h],
                end: [x, y + h],
            },
            ProfileSegment2d::Line {
                start: [x, y + h],
                end: [x, y],
            },
        ];
        return Ok(Some(ProfileLoop2d::from_segments(segs)?));
    }

    let r = rx.min(ry);
    let mut segs = Vec::with_capacity(8);
    if w - 2.0 * r > SVG_PT_TOL {
        segs.push(ProfileSegment2d::Line {
            start: [x + r, y],
            end: [x + w - r, y],
        });
    }
    segs.push(ProfileSegment2d::Arc {
        center: [x + w - r, y + r],
        radius: r,
        start_angle: -FRAC_PI_2,
        sweep: FRAC_PI_2,
    });
    if h - 2.0 * r > SVG_PT_TOL {
        segs.push(ProfileSegment2d::Line {
            start: [x + w, y + r],
            end: [x + w, y + h - r],
        });
    }
    segs.push(ProfileSegment2d::Arc {
        center: [x + w - r, y + h - r],
        radius: r,
        start_angle: 0.0,
        sweep: FRAC_PI_2,
    });
    if w - 2.0 * r > SVG_PT_TOL {
        segs.push(ProfileSegment2d::Line {
            start: [x + w - r, y + h],
            end: [x + r, y + h],
        });
    }
    segs.push(ProfileSegment2d::Arc {
        center: [x + r, y + h - r],
        radius: r,
        start_angle: FRAC_PI_2,
        sweep: FRAC_PI_2,
    });
    if h - 2.0 * r > SVG_PT_TOL {
        segs.push(ProfileSegment2d::Line {
            start: [x, y + h - r],
            end: [x, y + r],
        });
    }
    segs.push(ProfileSegment2d::Arc {
        center: [x + r, y + r],
        radius: r,
        start_angle: PI,
        sweep: FRAC_PI_2,
    });
    Ok(Some(ProfileLoop2d::from_segments(segs)?))
}

fn decode_svg_circle(attrs: &[(String, String)]) -> Result<Option<ProfileLoop2d>, IoError> {
    let cx = get_opt_len(attrs, "cx", 0.0)?;
    let cy = get_opt_len(attrs, "cy", 0.0)?;
    let r = get_opt_len(attrs, "r", 0.0)?;
    if r <= SVG_PT_TOL {
        return Ok(None);
    }
    Ok(Some(ProfileLoop2d::circle([cx, cy], r)?))
}

fn decode_svg_ellipse(attrs: &[(String, String)]) -> Result<Option<ProfileLoop2d>, IoError> {
    let cx = get_opt_len(attrs, "cx", 0.0)?;
    let cy = get_opt_len(attrs, "cy", 0.0)?;
    let rx = get_opt_len(attrs, "rx", 0.0)?;
    let ry = get_opt_len(attrs, "ry", 0.0)?;
    if rx <= SVG_PT_TOL || ry <= SVG_PT_TOL {
        return Ok(None);
    }
    if (rx - ry).abs() <= 1e-9 {
        return Ok(Some(ProfileLoop2d::circle([cx, cy], rx)?));
    }
    let w = FRAC_1_SQRT_2;
    let local: [([f64; 2], f64); 9] = [
        ([cx + rx, cy], 1.0),
        ([cx + rx, cy + ry], w),
        ([cx, cy + ry], 1.0),
        ([cx - rx, cy + ry], w),
        ([cx - rx, cy], 1.0),
        ([cx - rx, cy - ry], w),
        ([cx, cy - ry], 1.0),
        ([cx + rx, cy - ry], w),
        ([cx + rx, cy], 1.0),
    ];
    let ctrl: Vec<[f64; 3]> = local
        .iter()
        .map(|([px, py], wt)| [px * wt, py * wt, *wt])
        .collect();
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    let nc = NurbsCurve2d::new(2, knots, ctrl)?;
    Ok(Some(ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Nurbs(nc),
    ])?))
}

fn decode_svg_poly(points_raw: &str) -> Result<Option<ProfileLoop2d>, IoError> {
    let mut cursor = PathCursor::new(points_raw);
    let mut pts: Vec<[f64; 2]> = Vec::new();
    while let Some(x) = cursor.next_number()? {
        let Some(y) = cursor.next_number()? else {
            return Err(IoError::Parse {
                format: "SVG".to_string(),
                message: "odd number of coordinates in polygon/polyline points".to_string(),
            });
        };
        let pt = [x, y];
        if pts
            .last()
            .is_none_or(|&prev| (prev[0] - pt[0]).hypot(prev[1] - pt[1]) > SVG_PT_TOL)
        {
            pts.push(pt);
        }
    }
    if pts.len() >= 2
        && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && (first[0] - last[0]).hypot(first[1] - last[1]) <= SVG_PT_TOL
    {
        pts.pop();
    }
    if pts.len() < 3 {
        return Ok(None);
    }
    let mut segs = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        if (a[0] - b[0]).hypot(a[1] - b[1]) > SVG_PT_TOL {
            segs.push(ProfileSegment2d::Line { start: a, end: b });
        }
    }
    if segs.len() < 3 {
        return Ok(None);
    }
    Ok(Some(ProfileLoop2d::from_segments(segs)?))
}

fn decode_svg_path(d: &str) -> Result<Vec<ProfileLoop2d>, IoError> {
    let mut cursor = PathCursor::new(d);
    let mut loops: Vec<ProfileLoop2d> = Vec::new();
    let mut cur_segs: Vec<ProfileSegment2d> = Vec::new();
    let mut cur_pt = [0.0_f64, 0.0_f64];
    let mut subpath_start = [0.0_f64, 0.0_f64];
    let mut last_cubic_ctrl: Option<[f64; 2]> = None;
    let mut last_quad_ctrl: Option<[f64; 2]> = None;
    let mut active_cmd: Option<u8> = None;

    let flush_subpath = |segs: &mut Vec<ProfileSegment2d>,
                         cur: [f64; 2],
                         start: [f64; 2],
                         out: &mut Vec<ProfileLoop2d>|
     -> Result<(), IoError> {
        if segs.is_empty() {
            return Ok(());
        }
        if (cur[0] - start[0]).hypot(cur[1] - start[1]) > SVG_PT_TOL {
            segs.push(ProfileSegment2d::Line {
                start: cur,
                end: start,
            });
        }
        let taken = std::mem::take(segs);
        out.push(ProfileLoop2d::from_segments(taken)?);
        Ok(())
    };

    while !cursor.is_eof() {
        cursor.skip_ws_and_commas();
        if cursor.is_eof() {
            break;
        }
        if let Some(cmd) = cursor.peek_command() {
            cursor.advance(1);
            active_cmd = Some(cmd);
        }
        let Some(cmd) = active_cmd else {
            return Err(IoError::Parse {
                format: "SVG".to_string(),
                message: "SVG path data must start with a command".to_string(),
            });
        };

        match cmd {
            b'M' | b'm' => {
                if !cur_segs.is_empty() {
                    flush_subpath(&mut cur_segs, cur_pt, subpath_start, &mut loops)?;
                }
                let x = cursor.req_number("M x")?;
                let y = cursor.req_number("M y")?;
                cur_pt = if cmd == b'm' {
                    [cur_pt[0] + x, cur_pt[1] + y]
                } else {
                    [x, y]
                };
                subpath_start = cur_pt;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Subsequent coordinate pairs after M/m are implicit L/l.
                active_cmd = Some(if cmd == b'm' { b'l' } else { b'L' });
            }
            b'L' | b'l' => {
                let x = cursor.req_number("L x")?;
                let y = cursor.req_number("L y")?;
                let next = if cmd == b'l' {
                    [cur_pt[0] + x, cur_pt[1] + y]
                } else {
                    [x, y]
                };
                if (next[0] - cur_pt[0]).hypot(next[1] - cur_pt[1]) > SVG_PT_TOL {
                    cur_segs.push(ProfileSegment2d::Line {
                        start: cur_pt,
                        end: next,
                    });
                }
                cur_pt = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'H' | b'h' => {
                let x = cursor.req_number("H x")?;
                let next = if cmd == b'h' {
                    [cur_pt[0] + x, cur_pt[1]]
                } else {
                    [x, cur_pt[1]]
                };
                if (next[0] - cur_pt[0]).abs() > SVG_PT_TOL {
                    cur_segs.push(ProfileSegment2d::Line {
                        start: cur_pt,
                        end: next,
                    });
                }
                cur_pt = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'V' | b'v' => {
                let y = cursor.req_number("V y")?;
                let next = if cmd == b'v' {
                    [cur_pt[0], cur_pt[1] + y]
                } else {
                    [cur_pt[0], y]
                };
                if (next[1] - cur_pt[1]).abs() > SVG_PT_TOL {
                    cur_segs.push(ProfileSegment2d::Line {
                        start: cur_pt,
                        end: next,
                    });
                }
                cur_pt = next;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'C' | b'c' => {
                let x1 = cursor.req_number("C x1")?;
                let y1 = cursor.req_number("C y1")?;
                let x2 = cursor.req_number("C x2")?;
                let y2 = cursor.req_number("C y2")?;
                let x = cursor.req_number("C x")?;
                let y = cursor.req_number("C y")?;
                let (c1, c2, end) = if cmd == b'c' {
                    (
                        [cur_pt[0] + x1, cur_pt[1] + y1],
                        [cur_pt[0] + x2, cur_pt[1] + y2],
                        [cur_pt[0] + x, cur_pt[1] + y],
                    )
                } else {
                    ([x1, y1], [x2, y2], [x, y])
                };
                cur_segs.push(cubic_bezier_segment(cur_pt, c1, c2, end)?);
                cur_pt = end;
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
            }
            b'S' | b's' => {
                let x2 = cursor.req_number("S x2")?;
                let y2 = cursor.req_number("S y2")?;
                let x = cursor.req_number("S x")?;
                let y = cursor.req_number("S y")?;
                let c1 = if let Some(prev) = last_cubic_ctrl {
                    [2.0 * cur_pt[0] - prev[0], 2.0 * cur_pt[1] - prev[1]]
                } else {
                    cur_pt
                };
                let (c2, end) = if cmd == b's' {
                    (
                        [cur_pt[0] + x2, cur_pt[1] + y2],
                        [cur_pt[0] + x, cur_pt[1] + y],
                    )
                } else {
                    ([x2, y2], [x, y])
                };
                cur_segs.push(cubic_bezier_segment(cur_pt, c1, c2, end)?);
                cur_pt = end;
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
            }
            b'Q' | b'q' => {
                let x1 = cursor.req_number("Q x1")?;
                let y1 = cursor.req_number("Q y1")?;
                let x = cursor.req_number("Q x")?;
                let y = cursor.req_number("Q y")?;
                let (c1, end) = if cmd == b'q' {
                    (
                        [cur_pt[0] + x1, cur_pt[1] + y1],
                        [cur_pt[0] + x, cur_pt[1] + y],
                    )
                } else {
                    ([x1, y1], [x, y])
                };
                cur_segs.push(quad_bezier_segment(cur_pt, c1, end)?);
                cur_pt = end;
                last_quad_ctrl = Some(c1);
                last_cubic_ctrl = None;
            }
            b'T' | b't' => {
                let x = cursor.req_number("T x")?;
                let y = cursor.req_number("T y")?;
                let c1 = if let Some(prev) = last_quad_ctrl {
                    [2.0 * cur_pt[0] - prev[0], 2.0 * cur_pt[1] - prev[1]]
                } else {
                    cur_pt
                };
                let end = if cmd == b't' {
                    [cur_pt[0] + x, cur_pt[1] + y]
                } else {
                    [x, y]
                };
                cur_segs.push(quad_bezier_segment(cur_pt, c1, end)?);
                cur_pt = end;
                last_quad_ctrl = Some(c1);
                last_cubic_ctrl = None;
            }
            b'A' | b'a' => {
                let rx = cursor.req_number("A rx")?;
                let ry = cursor.req_number("A ry")?;
                let x_rot = cursor.req_number("A x-axis-rotation")?;
                let large_arc = cursor.req_flag("A large-arc-flag")?;
                let sweep = cursor.req_flag("A sweep-flag")?;
                let x = cursor.req_number("A x")?;
                let y = cursor.req_number("A y")?;
                let end = if cmd == b'a' {
                    [cur_pt[0] + x, cur_pt[1] + y]
                } else {
                    [x, y]
                };
                append_svg_arc_segments(
                    &mut cur_segs,
                    cur_pt,
                    end,
                    rx,
                    ry,
                    x_rot,
                    large_arc,
                    sweep,
                )?;
                cur_pt = end;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'Z' | b'z' => {
                flush_subpath(&mut cur_segs, cur_pt, subpath_start, &mut loops)?;
                cur_pt = subpath_start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                active_cmd = None;
            }
            other => {
                return Err(IoError::Parse {
                    format: "SVG".to_string(),
                    message: format!("unsupported SVG path command '{}'", other as char),
                });
            }
        }
    }

    if !cur_segs.is_empty() {
        flush_subpath(&mut cur_segs, cur_pt, subpath_start, &mut loops)?;
    }

    Ok(loops)
}

fn cubic_bezier_segment(
    p0: [f64; 2],
    c1: [f64; 2],
    c2: [f64; 2],
    p1: [f64; 2],
) -> Result<ProfileSegment2d, IoError> {
    let ctrl = vec![
        [p0[0], p0[1], 1.0],
        [c1[0], c1[1], 1.0],
        [c2[0], c2[1], 1.0],
        [p1[0], p1[1], 1.0],
    ];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    Ok(ProfileSegment2d::Nurbs(NurbsCurve2d::new(3, knots, ctrl)?))
}

fn quad_bezier_segment(
    p0: [f64; 2],
    c1: [f64; 2],
    p1: [f64; 2],
) -> Result<ProfileSegment2d, IoError> {
    let ctrl = vec![
        [p0[0], p0[1], 1.0],
        [c1[0], c1[1], 1.0],
        [p1[0], p1[1], 1.0],
    ];
    let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    Ok(ProfileSegment2d::Nurbs(NurbsCurve2d::new(2, knots, ctrl)?))
}

/// Converts an SVG elliptical arc (W3C SVG 1.1 Appendix F.6.5) into exact circular `Arc` or
/// rational quadratic NURBS segments.
#[allow(clippy::too_many_arguments)]
fn append_svg_arc_segments(
    out: &mut Vec<ProfileSegment2d>,
    p1: [f64; 2],
    p2: [f64; 2],
    rx_raw: f64,
    ry_raw: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep_flag: bool,
) -> Result<(), IoError> {
    if (p2[0] - p1[0]).hypot(p2[1] - p1[1]) <= SVG_PT_TOL {
        return Ok(());
    }
    let mut rx = rx_raw.abs();
    let mut ry = ry_raw.abs();
    if rx <= SVG_PT_TOL || ry <= SVG_PT_TOL {
        out.push(ProfileSegment2d::Line { start: p1, end: p2 });
        return Ok(());
    }

    let phi = x_rot_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    let dx2 = 0.5 * (p1[0] - p2[0]);
    let dy2 = 0.5 * (p1[1] - p2[1]);
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let scale = lambda.sqrt();
        rx *= scale;
        ry *= scale;
    }

    let rx_sq = rx * rx;
    let ry_sq = ry * ry;
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;
    let num = (rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq).max(0.0);
    let den = (rx_sq * y1p_sq + ry_sq * x1p_sq).max(1e-30);
    let coef = (num / den).sqrt() * if large_arc == sweep_flag { -1.0 } else { 1.0 };

    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + 0.5 * (p1[0] + p2[0]);
    let cy = sin_phi * cxp + cos_phi * cyp + 0.5 * (p1[1] + p2[1]);

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = uy.atan2(ux);
    let mut dtheta = (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
    if !sweep_flag && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep_flag && dtheta < 0.0 {
        dtheta += TAU;
    }

    if (rx - ry).abs() <= 1e-9 {
        let start_angle = (p1[1] - cy).atan2(p1[0] - cx);
        out.push(ProfileSegment2d::Arc {
            center: [canon_f64(cx), canon_f64(cy)],
            radius: rx,
            start_angle,
            sweep: dtheta,
        });
        return Ok(());
    }

    // Elliptical arc: split into <= 90 deg exact rational quadratic NURBS spans.
    let seg_count = ((dtheta.abs() / FRAC_PI_2).ceil() as usize).max(1);
    let step = dtheta / (seg_count as f64);
    let eval_ell = |ang: f64| -> [f64; 2] {
        let (s, c) = ang.sin_cos();
        [
            cx + rx * c * cos_phi - ry * s * sin_phi,
            cy + rx * c * sin_phi + ry * s * cos_phi,
        ]
    };
    let eval_tan = |ang: f64| -> [f64; 2] {
        let (s, c) = ang.sin_cos();
        [
            -rx * s * cos_phi - ry * c * sin_phi,
            -rx * s * sin_phi + ry * c * cos_phi,
        ]
    };
    for k in 0..seg_count {
        let a0 = theta1 + (k as f64) * step;
        let a1 = theta1 + ((k + 1) as f64) * step;
        let q0 = eval_ell(a0);
        let q2 = eval_ell(a1);
        let t0 = eval_tan(a0);
        let t1 = eval_tan(a1);
        // Intersect tangent lines at a0 and a1 for exact rational quadratic control point.
        let det = t0[0] * t1[1] - t0[1] * t1[0];
        let q1 = if det.abs() > 1e-12 {
            let rx_v = q2[0] - q0[0];
            let ry_v = q2[1] - q0[1];
            let s_param = (rx_v * t1[1] - ry_v * t1[0]) / det;
            [q0[0] + s_param * t0[0], q0[1] + s_param * t0[1]]
        } else {
            [0.5 * (q0[0] + q2[0]), 0.5 * (q0[1] + q2[1])]
        };
        let w = (0.5 * step).cos().abs().max(1e-6);
        let ctrl = vec![
            [q0[0], q0[1], 1.0],
            [q1[0] * w, q1[1] * w, w],
            [q2[0], q2[1], 1.0],
        ];
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        out.push(ProfileSegment2d::Nurbs(NurbsCurve2d::new(2, knots, ctrl)?));
    }
    Ok(())
}

struct PathCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PathCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.bytes.len());
    }

    fn skip_ws_and_commas(&mut self) {
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_whitespace() || self.bytes[self.pos] == b',')
        {
            self.pos += 1;
        }
    }

    fn peek_command(&self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        if b.is_ascii_alphabetic() {
            Some(b)
        } else {
            None
        }
    }

    fn next_number(&mut self) -> Result<Option<f64>, IoError> {
        self.skip_ws_and_commas();
        if self.is_eof() {
            return Ok(None);
        }
        let start = self.pos;
        if self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
            saw_digit = true;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                saw_digit = true;
            }
        }
        if !saw_digit {
            self.pos = start;
            return Ok(None);
        }
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E')
        {
            let exp_save = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len()
                && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
            {
                self.pos += 1;
            }
            let mut exp_digit = false;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
                exp_digit = true;
            }
            if !exp_digit {
                self.pos = exp_save;
            }
        }
        let token = &self.src[start..self.pos];
        let v: f64 = token.parse().map_err(|_| IoError::Parse {
            format: "SVG".to_string(),
            message: format!("invalid SVG number '{token}'"),
        })?;
        if !v.is_finite() {
            return Err(IoError::Parse {
                format: "SVG".to_string(),
                message: format!("non-finite SVG number '{token}'"),
            });
        }
        Ok(Some(canon_f64(v)))
    }

    fn req_number(&mut self, label: &str) -> Result<f64, IoError> {
        self.next_number()?.ok_or_else(|| IoError::Parse {
            format: "SVG".to_string(),
            message: format!("expected numeric argument for {label}"),
        })
    }

    fn req_flag(&mut self, label: &str) -> Result<bool, IoError> {
        self.skip_ws_and_commas();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(IoError::Parse {
                format: "SVG".to_string(),
                message: format!("expected arc flag (0 or 1) for {label}"),
            });
        };
        match b {
            b'0' => {
                self.pos += 1;
                Ok(false)
            }
            b'1' => {
                self.pos += 1;
                Ok(true)
            }
            _ => Err(IoError::Parse {
                format: "SVG".to_string(),
                message: format!("invalid arc flag '{}' for {label}", b as char),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_svg_profiles_extracts_exact_areas_for_rect_circle_polygon_and_path()
    -> Result<(), IoError> {
        let svg = r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="200mm" viewBox="0 0 200 200">
  <rect x="0" y="0" width="20" height="10"/>
  <circle cx="50" cy="10" r="6"/>
  <polygon points="80,0 90,0 90,10 85,15 80,10"/>
  <path d="M 110 0 H 130 V 10 h -10 v 10 H 110 Z"/>
  <path d="M 150 0 L 160 0 A 5 5 0 0 1 160 10 L 150 10 Z"/>
  <ellipse cx="185" cy="10" rx="8" ry="4"/>
</svg>"#;

        let profiles = import_svg_profiles(svg)?;
        assert_eq!(profiles.len(), 6);

        let mut areas: Vec<f64> = Vec::with_capacity(profiles.len());
        for p in &profiles {
            let norm = p.validate_and_normalize()?;
            areas.push(norm.outer.signed_area()?.abs());
        }
        areas.sort_by(|a, b| a.total_cmp(b));

        // Expected areas:
        // ellipse (rx=8, ry=4): pi * 8 * 4 = 100.53096491487338
        // polygon (10x10 square + 10x5/2 triangle): 100 + 25 = 125.0
        // circle (r=6): pi * 36 = 113.09733552923255
        // rounded-end path (10x10 rect + semicircle r=5): 100 + 0.5*pi*25 = 139.26990816987242
        // rect (20x10): 200.0
        // L-shaped path (20x10 + 10x10): 300.0
        let mut expected = [
            PI * 8.0 * 4.0,
            PI * 36.0,
            125.0,
            100.0 + 0.5 * PI * 25.0,
            200.0,
            300.0,
        ];
        expected.sort_by(|a, b| a.total_cmp(b));

        for (got, want) in areas.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "SVG imported area mismatch: got {got}, want {want}"
            );
        }

        // Verify cubic and quadratic Bezier path commands parse into closed profiles cleanly.
        let bezier_svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
  <path d="M 0 0 C 0 10 10 10 10 0 Q 5 -5 0 0 Z"/>
</svg>"#;
        let bez_profiles = import_svg_profiles(bezier_svg)?;
        assert_eq!(bez_profiles.len(), 1);
        let bez_area = bez_profiles[0]
            .validate_and_normalize()?
            .outer
            .signed_area()?
            .abs();
        assert!(bez_area > 50.0);

        Ok(())
    }
}
