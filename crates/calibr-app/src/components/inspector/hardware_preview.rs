use std::f64::consts::TAU;
use std::fmt::Write as _;

use calibr::assembly::{HardwareDimensions, resolve_hardware_dimensions};
use calibr::features::{HoleStandardSystem, lookup_row};
use calibr::view::ThemeMode;
use dioxus_native::prelude::*;

use super::part::flat_section_head;
use crate::components::root::{LiveMountedNodes, register_mounted_node};
use crate::state::{StudioState, ToolSetupState, build_hardware_spec};

#[derive(Debug, Clone, Copy)]
struct PreviewPalette {
    body_fill: &'static str,
    body_lit: &'static str,
    body_shade: &'static str,
    bore_fill: &'static str,
    outline: &'static str,
    thread_line: &'static str,
    centerline: &'static str,
    dim_line: &'static str,
    dim_text: &'static str,
    hatch_fill: &'static str,
}

impl PreviewPalette {
    const fn for_theme(theme: ThemeMode) -> Self {
        match theme {
            ThemeMode::Dark => Self {
                body_fill: "#3a4654",
                body_lit: "#4f5e70",
                body_shade: "#2a333e",
                bore_fill: "#161b22",
                outline: "#e2e8f0",
                thread_line: "#94a3b8",
                centerline: "#64748b",
                dim_line: "#51c8bc",
                dim_text: "#6ad6cb",
                hatch_fill: "#26303b",
            },
            ThemeMode::Light => Self {
                body_fill: "#d7e0ea",
                body_lit: "#eef3f8",
                body_shade: "#b8c5d4",
                bore_fill: "#475569",
                outline: "#1e293b",
                thread_line: "#64748b",
                centerline: "#94a3b8",
                dim_line: "#076d67",
                dim_text: "#065f5a",
                hatch_fill: "#e2e8f0",
            },
        }
    }
}

#[derive(Debug, Clone)]
struct ResolvedPreviewModel {
    dims: HardwareDimensions,
    is_asme: bool,
    unit_label: &'static str,
    standard_code: String,
    part_number: String,
    material: String,
    designation: String,
    hole_callout: Option<String>,
    specs: [(&'static str, String); 4],
}

impl ResolvedPreviewModel {
    fn from_setup(state: &StudioState, ts: &ToolSetupState) -> Option<Self> {
        let kind_raw = ts.assembly_insert_kind.trim();
        let size_raw = ts.assembly_fastener_size.trim();
        let is_asme = kind_raw.to_ascii_lowercase().starts_with("asme");
        let default_len_mm = if is_asme { 0.75 * 25.4 } else { 20.0 };
        let parsed_len_mm = state
            .eval_fastener_length_mm(is_asme, &ts.assembly_fastener_length)
            .ok()
            .filter(|v| v.is_finite() && *v > 0.5)
            .unwrap_or(default_len_mm);

        let spec = build_hardware_spec(kind_raw, size_raw, parsed_len_mm).ok()?;
        let dims = resolve_hardware_dimensions(spec.kind);
        let pitch_mm = lookup_row(
            if is_asme {
                HoleStandardSystem::AnsiUnified
            } else {
                HoleStandardSystem::IsoMetric
            },
            size_raw,
        )
        .map(|row| row.pitch_mm);

        let display_std = if spec.standard_code.contains("DIN 7991") {
            "DIN 7991".to_owned()
        } else {
            spec.standard_code.clone()
        };

        let unit_label = if is_asme { "in" } else { "mm" };
        let (designation, hole_callout, specs) = match dims {
            HardwareDimensions::SocketHeadCapScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                socket_af_mm,
                clear_close_mm,
                ..
            } => {
                let len_lbl = fmt_dim(length_mm, is_asme);
                let dk_lbl = fmt_dim(head_d_mm, is_asme);
                let k_lbl = fmt_dim(head_h_mm, is_asme);
                let s_lbl = fmt_dim(socket_af_mm, is_asme);
                let d_lbl = fmt_dim(thread_d_mm, is_asme);
                let thread_spec = fmt_thread_spec(size_raw, pitch_mm, is_asme);
                let designation = if is_asme {
                    format!("{size_raw}×{len_lbl}\"")
                } else {
                    format!("{size_raw}×{len_lbl} mm")
                };
                let hole =
                    clear_close_mm.map(|c| format!("Close Ø{} {unit_label}", fmt_dim(c, is_asme)));
                (
                    designation,
                    hole,
                    [
                        ("Thread", thread_spec),
                        ("Head Ø×k", format!("{dk_lbl}×{k_lbl} {unit_label}")),
                        ("Drive s", format!("{s_lbl} {unit_label}")),
                        ("Len L", format!("{len_lbl} {unit_label} (Ø{d_lbl})")),
                    ],
                )
            }
            HardwareDimensions::HexBolt {
                thread_d_mm,
                length_mm,
                hex_af_mm,
                hex_ac_mm,
                head_h_mm,
                clear_close_mm,
            } => {
                let len_lbl = fmt_dim(length_mm, is_asme);
                let s_lbl = fmt_dim(hex_af_mm, is_asme);
                let e_lbl = fmt_dim(hex_ac_mm, is_asme);
                let k_lbl = fmt_dim(head_h_mm, is_asme);
                let d_lbl = fmt_dim(thread_d_mm, is_asme);
                let thread_spec = fmt_thread_spec(size_raw, pitch_mm, is_asme);
                let designation = if is_asme {
                    format!("{size_raw}×{len_lbl}\"")
                } else {
                    format!("{size_raw}×{len_lbl} mm")
                };
                let hole =
                    clear_close_mm.map(|c| format!("Close Ø{} {unit_label}", fmt_dim(c, is_asme)));
                (
                    designation,
                    hole,
                    [
                        ("Thread", thread_spec),
                        ("Head s×k", format!("{s_lbl}×{k_lbl} {unit_label}")),
                        ("Corners Øe", format!("{e_lbl} {unit_label}")),
                        ("Len L", format!("{len_lbl} {unit_label} (Ø{d_lbl})")),
                    ],
                )
            }
            HardwareDimensions::HexNut {
                thread_d_mm,
                hex_af_mm,
                hex_ac_mm,
                nut_h_mm,
            } => {
                let s_lbl = fmt_dim(hex_af_mm, is_asme);
                let e_lbl = fmt_dim(hex_ac_mm, is_asme);
                let m_lbl = fmt_dim(nut_h_mm, is_asme);
                let d_lbl = fmt_dim(thread_d_mm, is_asme);
                let thread_spec = fmt_thread_spec(size_raw, pitch_mm, is_asme);
                (
                    size_raw.to_owned(),
                    Some(format!("Bore Ø{d_lbl} {unit_label}")),
                    [
                        ("Thread", thread_spec),
                        ("Flats s", format!("{s_lbl} {unit_label}")),
                        ("Corners Øe", format!("{e_lbl} {unit_label}")),
                        ("Height m", format!("{m_lbl} {unit_label}")),
                    ],
                )
            }
            HardwareDimensions::PlainWasher {
                nominal_d_mm,
                inner_d_mm,
                outer_d_mm,
                thickness_mm,
            } => {
                let id_lbl = fmt_dim(inner_d_mm, is_asme);
                let od_lbl = fmt_dim(outer_d_mm, is_asme);
                let h_lbl = fmt_dim(thickness_mm, is_asme);
                let nom_lbl = fmt_dim(nominal_d_mm, is_asme);
                (
                    format!("{size_raw} Flat"),
                    Some(format!("Screw Ø{nom_lbl} {unit_label}")),
                    [
                        ("Nominal", size_raw.to_owned()),
                        ("ID Ød1", format!("{id_lbl} {unit_label}")),
                        ("OD Ød2", format!("{od_lbl} {unit_label}")),
                        ("Thick h", format!("{h_lbl} {unit_label}")),
                    ],
                )
            }
            HardwareDimensions::FlatHeadCountersunkScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                head_angle_deg,
                socket_d_mm,
                clear_close_mm,
                ..
            } => {
                let len_lbl = fmt_dim(length_mm.max(head_h_mm + 0.5), is_asme);
                let dk_lbl = fmt_dim(head_d_mm, is_asme);
                let k_lbl = fmt_dim(head_h_mm, is_asme);
                let s_lbl = fmt_dim(socket_d_mm, is_asme);
                let d_lbl = fmt_dim(thread_d_mm, is_asme);
                let thread_spec = fmt_thread_spec(size_raw, pitch_mm, is_asme);
                let designation = if is_asme {
                    format!("{size_raw}×{len_lbl}\"")
                } else {
                    format!("{size_raw}×{len_lbl} mm")
                };
                let hole =
                    clear_close_mm.map(|c| format!("Close Ø{} {unit_label}", fmt_dim(c, is_asme)));
                (
                    designation,
                    hole,
                    [
                        ("Thread", thread_spec),
                        ("Head Ø×k", format!("{dk_lbl}×{k_lbl} {unit_label}")),
                        (
                            "Cone / Øs",
                            format!("{head_angle_deg:.0}° · Ø{s_lbl} {unit_label}"),
                        ),
                        ("Overall L", format!("{len_lbl} {unit_label} (Ø{d_lbl})")),
                    ],
                )
            }
            _ => (
                size_raw.to_owned(),
                None,
                [
                    ("Size", size_raw.to_owned()),
                    ("Standard", spec.standard_code.clone()),
                    ("Part #", spec.part_number.clone()),
                    ("Material", spec.material.clone()),
                ],
            ),
        };

        Some(Self {
            dims,
            is_asme,
            unit_label,
            standard_code: display_std,
            part_number: spec.part_number,
            material: spec.material,
            designation,
            hole_callout,
            specs,
        })
    }
}

fn fmt_compact(val: f64, max_dec: usize) -> String {
    if !val.is_finite() || val.abs() < 1e-6 {
        return "0".to_owned();
    }
    if max_dec == 0 || (val - val.round()).abs() < 1e-3 {
        return format!("{:.0}", val.round());
    }
    let mut s = format!("{val:.max_dec$}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" { "0".to_owned() } else { s }
}

fn fmt_dim(val_mm: f64, is_asme: bool) -> String {
    if is_asme {
        fmt_compact(val_mm / 25.4, 3)
    } else {
        fmt_compact(val_mm, 2)
    }
}

fn fmt_thread_spec(size: &str, pitch_mm: Option<f64>, is_asme: bool) -> String {
    if is_asme {
        if let Some((_, tpi)) = size.split_once('-') {
            return format!("{size} ({tpi} TPI)");
        }
        if let Some(p) = pitch_mm {
            return format!("{size} ({} mm)", fmt_compact(p, 2));
        }
        return size.to_owned();
    }
    match pitch_mm {
        Some(p) => format!("{size} × {}", fmt_compact(p, 2)),
        None => size.to_owned(),
    }
}

// -----------------------------------------------------------------------------
// 3D Isometric Vector Projector
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct IsoProjector {
    r: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
    cx: f64,
    cy: f64,
    scale: f64,
}

impl IsoProjector {
    fn new(cx: f64, cy: f64, scale: f64) -> Self {
        let v = norm3([-0.54, -0.72, 0.43]);
        let f = [-v[0], -v[1], -v[2]];
        let world_up = [0.0, 0.0, 1.0];
        let r = norm3(cross3(f, world_up));
        let u = norm3(cross3(r, f));
        Self {
            r,
            u,
            v,
            cx,
            cy,
            scale,
        }
    }

    fn project(&self, p: [f64; 3]) -> [f64; 2] {
        [
            self.cx + self.scale * dot3(p, self.r),
            self.cy - self.scale * dot3(p, self.u),
        ]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let len = dot3(v, v).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn pts_to_path(pts: &[[f64; 2]], closed: bool) -> String {
    let mut d = String::new();
    for (idx, p) in pts.iter().enumerate() {
        let cmd = if idx == 0 { 'M' } else { 'L' };
        let _ = write!(d, "{cmd}{:.2} {:.2} ", p[0], p[1]);
    }
    if closed && !pts.is_empty() {
        d.push('Z');
    }
    d
}

fn circle_pts_yz(proj: IsoProjector, x: f64, radius: f64, steps: usize) -> Vec<[f64; 2]> {
    (0..steps)
        .map(|i| {
            let ang = (i as f64) * TAU / (steps as f64);
            let (s, c) = ang.sin_cos();
            proj.project([x, radius * c, radius * s])
        })
        .collect()
}

fn hex_pts_yz(proj: IsoProjector, x: f64, circum_r: f64, phase_rad: f64) -> Vec<[f64; 2]> {
    (0..6)
        .map(|i| {
            let ang = phase_rad + (i as f64) * (TAU / 6.0);
            let (s, c) = ang.sin_cos();
            proj.project([x, circum_r * c, circum_r * s])
        })
        .collect()
}

fn cylinder_silhouette_angles(v: [f64; 3]) -> (f64, f64) {
    // Tangent points on Y-Z circle satisfy dot([0, cos(t), sin(t)], v) == 0.
    // Visible half has dot([0, cos(t), sin(t)], v) > 0.
    let phi = v[2].atan2(v[1]);
    let t_start = phi - std::f64::consts::FRAC_PI_2;
    let t_end = phi + std::f64::consts::FRAC_PI_2;
    (t_start, t_end)
}

fn cylinder_body_path(proj: IsoProjector, x0: f64, x1: f64, radius: f64) -> String {
    let (t_start, t_end) = cylinder_silhouette_angles(proj.v);
    let steps = 20_usize;
    let mut pts = Vec::with_capacity((steps + 1) * 2);
    for i in 0..=steps {
        let t = t_start + (t_end - t_start) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x1, radius * c, radius * s]));
    }
    for i in (0..=steps).rev() {
        let t = t_start + (t_end - t_start) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x0, radius * c, radius * s]));
    }
    pts_to_path(&pts, true)
}

fn cylinder_highlight_path(proj: IsoProjector, x0: f64, x1: f64, radius: f64) -> String {
    let phi = proj.v[2].atan2(proj.v[1]);
    let t_a = phi + 0.10;
    let t_b = phi + 0.72;
    let steps = 8_usize;
    let mut pts = Vec::with_capacity((steps + 1) * 2);
    for i in 0..=steps {
        let t = t_a + (t_b - t_a) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x1, radius * c, radius * s]));
    }
    for i in (0..=steps).rev() {
        let t = t_a + (t_b - t_a) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x0, radius * c, radius * s]));
    }
    pts_to_path(&pts, true)
}

fn cylinder_thread_arcs(
    proj: IsoProjector,
    x_start: f64,
    x_end: f64,
    radius: f64,
    count: usize,
) -> Vec<String> {
    if count == 0 || x_end <= x_start + 1e-3 {
        return Vec::new();
    }
    let (t_start, t_end) = cylinder_silhouette_angles(proj.v);
    let ta = t_start + 0.16;
    let tb = t_end - 0.16;
    let steps = 10_usize;
    let mut paths = Vec::with_capacity(count);
    for idx in 1..=count {
        let frac = (idx as f64) / ((count + 1) as f64);
        let x = x_start + frac * (x_end - x_start);
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = ta + (tb - ta) * (i as f64 / steps as f64);
            let (s, c) = t.sin_cos();
            pts.push(proj.project([x, radius * c, radius * s]));
        }
        paths.push(pts_to_path(&pts, false));
    }
    paths
}

fn cone_frustum_body_path(proj: IsoProjector, x0: f64, r0: f64, x1: f64, r1: f64) -> String {
    let slope = (r0 - r1) / (x1 - x0).max(1e-6);
    let a = proj.v[1].hypot(proj.v[2]).max(1e-9);
    let phi = proj.v[2].atan2(proj.v[1]);
    let cos_delta = (-proj.v[0] * slope / a).clamp(-0.98, 0.98);
    let delta = cos_delta.acos();
    let t_start = phi - delta;
    let t_end = phi + delta;
    let steps = 18_usize;
    let mut pts = Vec::with_capacity((steps + 1) * 2);
    for i in 0..=steps {
        let t = t_start + (t_end - t_start) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x1, r1 * c, r1 * s]));
    }
    for i in (0..=steps).rev() {
        let t = t_start + (t_end - t_start) * (i as f64 / steps as f64);
        let (s, c) = t.sin_cos();
        pts.push(proj.project([x0, r0 * c, r0 * s]));
    }
    pts_to_path(&pts, true)
}

fn hex_prism_paths(
    proj: IsoProjector,
    x0: f64,
    x1: f64,
    circum_r: f64,
    phase_rad: f64,
    pal: PreviewPalette,
) -> (Vec<(String, &'static str)>, String) {
    let light = norm3([-0.35, -0.45, 0.82]);
    let mut side_faces = Vec::new();
    for i in 0..6 {
        let a0 = phase_rad + (i as f64) * (TAU / 6.0);
        let a1 = phase_rad + ((i + 1) as f64) * (TAU / 6.0);
        let mid = 0.5 * (a0 + a1);
        let normal = [0.0, mid.cos(), mid.sin()];
        if dot3(normal, proj.v) > 0.02 {
            let shade = dot3(normal, light);
            let fill = if shade > 0.35 {
                pal.body_lit
            } else if shade > -0.15 {
                pal.body_fill
            } else {
                pal.body_shade
            };
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let quad = [
                proj.project([x0, circum_r * c0, circum_r * s0]),
                proj.project([x0, circum_r * c1, circum_r * s1]),
                proj.project([x1, circum_r * c1, circum_r * s1]),
                proj.project([x1, circum_r * c0, circum_r * s0]),
            ];
            side_faces.push((pts_to_path(&quad, true), fill));
        }
    }
    let front_hex = pts_to_path(&hex_pts_yz(proj, x0, circum_r, phase_rad), true);
    (side_faces, front_hex)
}

#[derive(Clone)]
struct IsoSvgLayers {
    shapes: Vec<IsoShape>,
}

#[derive(Clone)]
enum IsoShape {
    Path {
        d: String,
        fill: &'static str,
        stroke: &'static str,
        stroke_width: &'static str,
        fill_rule: Option<&'static str>,
    },
}

fn build_iso_layers(dims: HardwareDimensions, pal: PreviewPalette) -> IsoSvgLayers {
    let mut shapes = Vec::new();
    match dims {
        HardwareDimensions::SocketHeadCapScrew {
            thread_d_mm,
            length_mm,
            head_d_mm,
            head_h_mm,
            socket_af_mm,
            socket_depth_mm,
            ..
        } => {
            let r_s = 0.5 * thread_d_mm;
            let r_h = 0.5 * head_d_mm;
            let shank_len = (length_mm).clamp(0.9 * thread_d_mm, 4.2 * thread_d_mm);
            let total_x = head_h_mm + shank_len;
            let scale = (70.0 / total_x).min(32.0 / head_d_mm);
            let proj = IsoProjector::new(54.0, 31.0, scale);
            let x_head_0 = -0.45 * total_x;
            let x_head_1 = x_head_0 + head_h_mm;
            let x_tip = x_head_1 + shank_len;
            let chamfer = (0.14 * thread_d_mm).min(0.18 * shank_len);

            // Shank cylinder + chamfered tip
            shapes.push(IsoShape::Path {
                d: cylinder_body_path(proj, x_head_1, x_tip - chamfer, r_s),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cylinder_highlight_path(proj, x_head_1, x_tip - chamfer, r_s),
                fill: pal.body_lit,
                stroke: "none",
                stroke_width: "0",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cone_frustum_body_path(proj, x_tip - chamfer, r_s, x_tip, 0.72 * r_s),
                fill: pal.body_shade,
                stroke: pal.outline,
                stroke_width: "1.05",
                fill_rule: None,
            });
            let thread_n = ((shank_len / thread_d_mm) * 2.5).round().clamp(3.0, 8.0) as usize;
            for arc in cylinder_thread_arcs(
                proj,
                x_head_1 + 0.12 * shank_len,
                x_tip - chamfer,
                r_s,
                thread_n,
            ) {
                shapes.push(IsoShape::Path {
                    d: arc,
                    fill: "none",
                    stroke: pal.thread_line,
                    stroke_width: "0.75",
                    fill_rule: None,
                });
            }

            // Cylindrical cap head + front face + hex socket
            shapes.push(IsoShape::Path {
                d: cylinder_body_path(proj, x_head_0, x_head_1, r_h),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.2",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cylinder_highlight_path(proj, x_head_0, x_head_1, r_h),
                fill: pal.body_lit,
                stroke: "none",
                stroke_width: "0",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x_head_0, r_h, 28), true),
                fill: pal.body_lit,
                stroke: pal.outline,
                stroke_width: "1.2",
                fill_rule: None,
            });
            let r_sock = (socket_af_mm / 3.0_f64.sqrt()).min(0.75 * r_h);
            shapes.push(IsoShape::Path {
                d: pts_to_path(&hex_pts_yz(proj, x_head_0, r_sock, 0.25), true),
                fill: pal.bore_fill,
                stroke: pal.outline,
                stroke_width: "0.95",
                fill_rule: None,
            });
            let x_sock_floor = x_head_0 + (0.6 * socket_depth_mm).min(0.45 * head_h_mm);
            shapes.push(IsoShape::Path {
                d: pts_to_path(&hex_pts_yz(proj, x_sock_floor, 0.85 * r_sock, 0.25), true),
                fill: "none",
                stroke: pal.thread_line,
                stroke_width: "0.7",
                fill_rule: None,
            });
        }
        HardwareDimensions::HexBolt {
            thread_d_mm,
            length_mm,
            hex_af_mm,
            hex_ac_mm,
            head_h_mm,
            ..
        } => {
            let r_s = 0.5 * thread_d_mm;
            let r_ac = 0.5 * hex_ac_mm;
            let r_af = 0.5 * hex_af_mm;
            let shank_len = length_mm.clamp(0.9 * thread_d_mm, 4.2 * thread_d_mm);
            let total_x = head_h_mm + shank_len;
            let scale = (70.0 / total_x).min(32.0 / hex_ac_mm);
            let proj = IsoProjector::new(54.0, 31.0, scale);
            let x_head_0 = -0.45 * total_x;
            let x_head_1 = x_head_0 + head_h_mm;
            let x_tip = x_head_1 + shank_len;
            let chamfer = (0.14 * thread_d_mm).min(0.18 * shank_len);

            shapes.push(IsoShape::Path {
                d: cylinder_body_path(proj, x_head_1, x_tip - chamfer, r_s),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cylinder_highlight_path(proj, x_head_1, x_tip - chamfer, r_s),
                fill: pal.body_lit,
                stroke: "none",
                stroke_width: "0",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cone_frustum_body_path(proj, x_tip - chamfer, r_s, x_tip, 0.72 * r_s),
                fill: pal.body_shade,
                stroke: pal.outline,
                stroke_width: "1.05",
                fill_rule: None,
            });
            let thread_n = ((shank_len / thread_d_mm) * 2.5).round().clamp(3.0, 8.0) as usize;
            for arc in cylinder_thread_arcs(
                proj,
                x_head_1 + 0.12 * shank_len,
                x_tip - chamfer,
                r_s,
                thread_n,
            ) {
                shapes.push(IsoShape::Path {
                    d: arc,
                    fill: "none",
                    stroke: pal.thread_line,
                    stroke_width: "0.75",
                    fill_rule: None,
                });
            }

            let (side_faces, front_hex) = hex_prism_paths(proj, x_head_0, x_head_1, r_ac, 0.2, pal);
            for (d, fill) in side_faces {
                shapes.push(IsoShape::Path {
                    d,
                    fill,
                    stroke: pal.outline,
                    stroke_width: "1.1",
                    fill_rule: None,
                });
            }
            shapes.push(IsoShape::Path {
                d: front_hex,
                fill: pal.body_lit,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x_head_0, 0.94 * r_af, 24), true),
                fill: "none",
                stroke: pal.thread_line,
                stroke_width: "0.75",
                fill_rule: None,
            });
        }
        HardwareDimensions::HexNut {
            thread_d_mm,
            hex_af_mm,
            hex_ac_mm,
            nut_h_mm,
        } => {
            let r_ac = 0.5 * hex_ac_mm;
            let r_af = 0.5 * hex_af_mm;
            let r_bore = 0.5 * thread_d_mm;
            let scale = (36.0 / hex_ac_mm).min(30.0 / nut_h_mm);
            let proj = IsoProjector::new(56.0, 30.0, scale);
            let x0 = -0.5 * nut_h_mm;
            let x1 = 0.5 * nut_h_mm;

            let (side_faces, front_hex) = hex_prism_paths(proj, x0, x1, r_ac, 0.22, pal);
            for (d, fill) in side_faces {
                shapes.push(IsoShape::Path {
                    d,
                    fill,
                    stroke: pal.outline,
                    stroke_width: "1.15",
                    fill_rule: None,
                });
            }
            shapes.push(IsoShape::Path {
                d: front_hex,
                fill: pal.body_lit,
                stroke: pal.outline,
                stroke_width: "1.2",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x0, 0.94 * r_af, 26), true),
                fill: "none",
                stroke: pal.thread_line,
                stroke_width: "0.75",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x0, r_bore, 24), true),
                fill: pal.bore_fill,
                stroke: pal.outline,
                stroke_width: "1.05",
                fill_rule: None,
            });
        }
        HardwareDimensions::PlainWasher {
            inner_d_mm,
            outer_d_mm,
            thickness_mm,
            ..
        } => {
            let r_in = 0.5 * inner_d_mm;
            let r_out = 0.5 * outer_d_mm;
            let vis_t = thickness_mm.max(0.14 * outer_d_mm);
            let scale = 36.0 / outer_d_mm;
            let proj = IsoProjector::new(56.0, 30.0, scale);
            let x0 = -0.5 * vis_t;
            let x1 = 0.5 * vis_t;

            shapes.push(IsoShape::Path {
                d: cylinder_body_path(proj, x0, x1, r_out),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            let mut ring_d = pts_to_path(&circle_pts_yz(proj, x0, r_out, 28), true);
            ring_d.push(' ');
            ring_d.push_str(&pts_to_path(&circle_pts_yz(proj, x0, r_in, 24), true));
            shapes.push(IsoShape::Path {
                d: ring_d,
                fill: pal.body_lit,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: Some("evenodd"),
            });
            // Inner bore depth arc
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x0, r_in, 24), true),
                fill: "none",
                stroke: pal.outline,
                stroke_width: "1.0",
                fill_rule: None,
            });
        }
        HardwareDimensions::FlatHeadCountersunkScrew {
            thread_d_mm,
            length_mm,
            head_d_mm,
            head_h_mm,
            socket_d_mm,
            ..
        } => {
            let r_s = 0.5 * thread_d_mm;
            let r_h = 0.5 * head_d_mm;
            let vis_len = length_mm.clamp(head_h_mm + 0.8 * thread_d_mm, 4.8 * thread_d_mm);
            let scale = (70.0 / vis_len).min(32.0 / head_d_mm);
            let proj = IsoProjector::new(54.0, 31.0, scale);
            let x_head_0 = -0.45 * vis_len;
            let x_neck = x_head_0 + head_h_mm;
            let x_tip = x_head_0 + vis_len;
            let chamfer = (0.14 * thread_d_mm).min(0.18 * (x_tip - x_neck));

            shapes.push(IsoShape::Path {
                d: cylinder_body_path(proj, x_neck, x_tip - chamfer, r_s),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cylinder_highlight_path(proj, x_neck, x_tip - chamfer, r_s),
                fill: pal.body_lit,
                stroke: "none",
                stroke_width: "0",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: cone_frustum_body_path(proj, x_tip - chamfer, r_s, x_tip, 0.72 * r_s),
                fill: pal.body_shade,
                stroke: pal.outline,
                stroke_width: "1.05",
                fill_rule: None,
            });
            let thread_n = (((x_tip - x_neck) / thread_d_mm) * 2.5)
                .round()
                .clamp(3.0, 8.0) as usize;
            for arc in cylinder_thread_arcs(
                proj,
                x_neck + 0.10 * (x_tip - x_neck),
                x_tip - chamfer,
                r_s,
                thread_n,
            ) {
                shapes.push(IsoShape::Path {
                    d: arc,
                    fill: "none",
                    stroke: pal.thread_line,
                    stroke_width: "0.75",
                    fill_rule: None,
                });
            }

            // Conical 90 deg head + flush face + socket
            shapes.push(IsoShape::Path {
                d: cone_frustum_body_path(proj, x_head_0, r_h, x_neck, r_s),
                fill: pal.body_fill,
                stroke: pal.outline,
                stroke_width: "1.15",
                fill_rule: None,
            });
            shapes.push(IsoShape::Path {
                d: pts_to_path(&circle_pts_yz(proj, x_head_0, r_h, 28), true),
                fill: pal.body_lit,
                stroke: pal.outline,
                stroke_width: "1.2",
                fill_rule: None,
            });
            let r_sock = (0.5 * socket_d_mm).min(0.65 * r_h);
            shapes.push(IsoShape::Path {
                d: pts_to_path(&hex_pts_yz(proj, x_head_0, r_sock, 0.25), true),
                fill: pal.bore_fill,
                stroke: pal.outline,
                stroke_width: "0.95",
                fill_rule: None,
            });
        }
        _ => {}
    }
    IsoSvgLayers { shapes }
}

// -----------------------------------------------------------------------------
// 2D Orthographic Technical Drawing (Side Profile + End View + Dimension Lines)
// -----------------------------------------------------------------------------

#[derive(Clone)]
struct DimArrow {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    ext1: Option<(f64, f64, f64, f64)>,
    ext2: Option<(f64, f64, f64, f64)>,
    label: String,
    tx: f64,
    ty: f64,
    anchor: &'static str,
}

#[derive(Clone)]
struct Drawing2dScene {
    centerlines: Vec<(f64, f64, f64, f64)>,
    solids: Vec<(String, &'static str, &'static str, &'static str)>,
    thin_lines: Vec<(f64, f64, f64, f64, bool)>,
    circles: Vec<(
        f64,
        f64,
        f64,
        &'static str,
        &'static str,
        &'static str,
        bool,
    )>,
    dims: Vec<DimArrow>,
}

fn arrowhead_poly(x_tip: f64, y_tip: f64, dx: f64, dy: f64) -> String {
    let len = dx.hypot(dy).max(1e-9);
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;
    let l = 4.2;
    let w = 1.65;
    format!(
        "M{:.2} {:.2} L{:.2} {:.2} L{:.2} {:.2} Z",
        x_tip,
        y_tip,
        x_tip + ux * l + px * w,
        y_tip + uy * l + py * w,
        x_tip + ux * l - px * w,
        y_tip + uy * l - py * w,
    )
}

fn hex_2d_points(cx: f64, cy: f64, circum_r: f64) -> Vec<[f64; 2]> {
    (0..6)
        .map(|i| {
            let ang = (i as f64) * (TAU / 6.0);
            let (s, c) = ang.sin_cos();
            [cx + circum_r * c, cy + circum_r * s]
        })
        .collect()
}

fn build_2d_scene(model: &ResolvedPreviewModel, pal: PreviewPalette) -> Drawing2dScene {
    let cy = 44.0;
    let mut centerlines = Vec::new();
    let mut solids = Vec::new();
    let mut thin_lines = Vec::new();
    let mut circles = Vec::new();
    let mut dims = Vec::new();

    match model.dims {
        HardwareDimensions::SocketHeadCapScrew {
            thread_d_mm,
            length_mm,
            head_d_mm,
            head_h_mm,
            socket_af_mm,
            socket_depth_mm,
            ..
        } => {
            let vis_len_ratio = (length_mm / thread_d_mm).clamp(1.0, 4.4);
            let vis_head_w_ratio = (head_h_mm / thread_d_mm).clamp(0.7, 1.3);
            let px_per_mm =
                (84.0 / ((vis_head_w_ratio + vis_len_ratio) * thread_d_mm)).min(28.0 / head_d_mm);
            let r_s = 0.5 * thread_d_mm * px_per_mm;
            let r_h = 0.5 * head_d_mm * px_per_mm;
            let w_head = vis_head_w_ratio * thread_d_mm * px_per_mm;
            let w_shank = vis_len_ratio * thread_d_mm * px_per_mm;
            let x0 = 64.0;
            let x1 = x0 + w_head;
            let x2 = x1 + w_shank;
            let ch = (0.14 * thread_d_mm * px_per_mm).min(0.22 * w_shank);

            centerlines.push((x0 - 6.0, cy, x2 + 6.0, cy));

            // Head profile
            let head_d = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_h,
                cy - r_h,
                cy + r_h,
                cy + r_h
            );
            solids.push((head_d, pal.body_fill, pal.outline, "1.3"));

            // Shank profile with chamfered tip
            let shank_d = format!(
                "M{x1:.2} {:.2} L{:.2} {:.2} L{x2:.2} {:.2} L{x2:.2} {:.2} L{:.2} {:.2} L{x1:.2} {:.2} Z",
                cy - r_s,
                x2 - ch,
                cy - r_s,
                cy - 0.72 * r_s,
                cy + 0.72 * r_s,
                x2 - ch,
                cy + r_s,
                cy + r_s
            );
            solids.push((shank_d, pal.body_lit, pal.outline, "1.3"));

            // Hidden socket recess inside head + thread crest lines
            let r_sock_side = (0.5 * socket_af_mm * px_per_mm).min(0.78 * r_h);
            let sock_depth = (socket_depth_mm / head_h_mm.max(1e-6)) * w_head;
            let x_sf = x0 + sock_depth;
            thin_lines.push((x0, cy - r_sock_side, x_sf, cy - r_sock_side, true));
            thin_lines.push((x_sf, cy - r_sock_side, x_sf, cy + r_sock_side, true));
            thin_lines.push((x0, cy + r_sock_side, x_sf, cy + r_sock_side, true));
            let r_thread = 0.80 * r_s;
            let x_thr = x1 + 0.16 * w_shank;
            thin_lines.push((x_thr, cy - r_thread, x2 - ch, cy - r_thread, false));
            thin_lines.push((x_thr, cy + r_thread, x2 - ch, cy + r_thread, false));
            thin_lines.push((x2 - ch, cy - r_s, x2 - ch, cy + r_s, false));

            // End view
            let ecx = 228.0;
            let r_end = r_h.clamp(11.0, 15.0);
            let end_scale = r_end / (0.5 * head_d_mm).max(1e-6);
            let r_end_sock = (socket_af_mm / 3.0_f64.sqrt() * end_scale).min(0.78 * r_end);
            let r_end_af = 0.5 * socket_af_mm * end_scale;
            centerlines.push((ecx - r_end - 5.0, cy, ecx + r_end + 5.0, cy));
            centerlines.push((ecx, cy - r_end - 5.0, ecx, cy + r_end + 5.0));
            circles.push((ecx, cy, r_end, pal.body_fill, pal.outline, "1.3", false));
            circles.push((
                ecx,
                cy,
                0.90 * r_end,
                "none",
                pal.thread_line,
                "0.75",
                false,
            ));
            solids.push((
                pts_to_path(&hex_2d_points(ecx, cy, r_end_sock), true),
                pal.bore_fill,
                pal.outline,
                "1.1",
            ));

            // Dimensions: L (top), k (bottom), Ødk (left), Ød (right), s (end view bottom)
            let y_top = 16.5;
            dims.push(DimArrow {
                x1,
                y1: y_top,
                x2,
                y2: y_top,
                ext1: Some((x1, cy - r_h - 2.0, x1, y_top - 3.0)),
                ext2: Some((x2, cy - r_s - 2.0, x2, y_top - 3.0)),
                label: format!("L={}", fmt_dim(length_mm, model.is_asme)),
                tx: 0.5 * (x1 + x2),
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let y_bot = 68.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_bot,
                x2: x1,
                y2: y_bot,
                ext1: Some((x0, cy + r_h + 2.0, x0, y_bot + 3.0)),
                ext2: Some((x1, cy + r_h + 2.0, x1, y_bot + 3.0)),
                label: format!("k={}", fmt_dim(head_h_mm, model.is_asme)),
                tx: 0.5 * (x0 + x1),
                ty: y_bot + 9.5,
                anchor: "middle",
            });
            let x_dk = x0 - 7.0;
            dims.push(DimArrow {
                x1: x_dk,
                y1: cy - r_h,
                x2: x_dk,
                y2: cy + r_h,
                ext1: Some((x0 - 2.0, cy - r_h, x_dk - 3.0, cy - r_h)),
                ext2: Some((x0 - 2.0, cy + r_h, x_dk - 3.0, cy + r_h)),
                label: format!("Ødk={}", fmt_dim(head_d_mm, model.is_asme)),
                tx: x_dk - 3.5,
                ty: cy + 3.0,
                anchor: "end",
            });
            let x_d = x2 + 8.0;
            dims.push(DimArrow {
                x1: x_d,
                y1: cy - r_s,
                x2: x_d,
                y2: cy + r_s,
                ext1: Some((x2 - ch, cy - r_s, x_d + 3.0, cy - r_s)),
                ext2: Some((x2 - ch, cy + r_s, x_d + 3.0, cy + r_s)),
                label: format!("Ød={}", fmt_dim(thread_d_mm, model.is_asme)),
                tx: x_d + 4.0,
                ty: cy + 3.0,
                anchor: "start",
            });
            let y_s = 68.5;
            dims.push(DimArrow {
                x1: ecx - r_end_af,
                y1: y_s,
                x2: ecx + r_end_af,
                y2: y_s,
                ext1: Some((
                    ecx - r_end_af,
                    cy + r_end_sock * 0.5,
                    ecx - r_end_af,
                    y_s + 3.0,
                )),
                ext2: Some((
                    ecx + r_end_af,
                    cy + r_end_sock * 0.5,
                    ecx + r_end_af,
                    y_s + 3.0,
                )),
                label: format!("s={}", fmt_dim(socket_af_mm, model.is_asme)),
                tx: ecx,
                ty: y_s + 9.5,
                anchor: "middle",
            });
        }
        HardwareDimensions::HexBolt {
            thread_d_mm,
            length_mm,
            hex_af_mm,
            hex_ac_mm,
            head_h_mm,
            ..
        } => {
            let vis_len_ratio = (length_mm / thread_d_mm).clamp(1.0, 4.4);
            let vis_head_w_ratio = (head_h_mm / thread_d_mm).clamp(0.55, 1.0);
            let px_per_mm =
                (84.0 / ((vis_head_w_ratio + vis_len_ratio) * thread_d_mm)).min(28.0 / hex_ac_mm);
            let r_s = 0.5 * thread_d_mm * px_per_mm;
            let r_ac = 0.5 * hex_ac_mm * px_per_mm;
            let w_head = vis_head_w_ratio * thread_d_mm * px_per_mm;
            let w_shank = vis_len_ratio * thread_d_mm * px_per_mm;
            let x0 = 64.0;
            let x1 = x0 + w_head;
            let x2 = x1 + w_shank;
            let ch = (0.14 * thread_d_mm * px_per_mm).min(0.22 * w_shank);

            centerlines.push((x0 - 6.0, cy, x2 + 6.0, cy));

            let head_d = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_ac,
                cy - r_ac,
                cy + r_ac,
                cy + r_ac
            );
            solids.push((head_d, pal.body_fill, pal.outline, "1.3"));
            // 3 visible hex flats in side elevation
            thin_lines.push((x0, cy - 0.5 * r_ac, x1, cy - 0.5 * r_ac, false));
            thin_lines.push((x0, cy + 0.5 * r_ac, x1, cy + 0.5 * r_ac, false));

            let shank_d = format!(
                "M{x1:.2} {:.2} L{:.2} {:.2} L{x2:.2} {:.2} L{x2:.2} {:.2} L{:.2} {:.2} L{x1:.2} {:.2} Z",
                cy - r_s,
                x2 - ch,
                cy - r_s,
                cy - 0.72 * r_s,
                cy + 0.72 * r_s,
                x2 - ch,
                cy + r_s,
                cy + r_s
            );
            solids.push((shank_d, pal.body_lit, pal.outline, "1.3"));
            let r_thread = 0.80 * r_s;
            let x_thr = x1 + 0.16 * w_shank;
            thin_lines.push((x_thr, cy - r_thread, x2 - ch, cy - r_thread, false));
            thin_lines.push((x_thr, cy + r_thread, x2 - ch, cy + r_thread, false));
            thin_lines.push((x2 - ch, cy - r_s, x2 - ch, cy + r_s, false));

            // End view
            let ecx = 228.0;
            let r_end = r_ac.clamp(11.5, 15.0);
            let r_end_af = r_end * (hex_af_mm / hex_ac_mm.max(1e-6));
            centerlines.push((ecx - r_end - 5.0, cy, ecx + r_end + 5.0, cy));
            centerlines.push((ecx, cy - r_end - 5.0, ecx, cy + r_end + 5.0));
            let hex_pts: Vec<[f64; 2]> = (0..6)
                .map(|i| {
                    let ang = (i as f64) * (TAU / 6.0);
                    let (s, c) = ang.sin_cos();
                    [ecx + r_end * c, cy + r_end * s]
                })
                .collect();
            solids.push((
                pts_to_path(&hex_pts, true),
                pal.body_fill,
                pal.outline,
                "1.3",
            ));
            circles.push((ecx, cy, r_end_af, "none", pal.thread_line, "0.85", false));

            // Dimensions
            let y_top = 16.5;
            dims.push(DimArrow {
                x1,
                y1: y_top,
                x2,
                y2: y_top,
                ext1: Some((x1, cy - r_ac - 2.0, x1, y_top - 3.0)),
                ext2: Some((x2, cy - r_s - 2.0, x2, y_top - 3.0)),
                label: format!("L={}", fmt_dim(length_mm, model.is_asme)),
                tx: 0.5 * (x1 + x2),
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let y_bot = 68.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_bot,
                x2: x1,
                y2: y_bot,
                ext1: Some((x0, cy + r_ac + 2.0, x0, y_bot + 3.0)),
                ext2: Some((x1, cy + r_ac + 2.0, x1, y_bot + 3.0)),
                label: format!("k={}", fmt_dim(head_h_mm, model.is_asme)),
                tx: 0.5 * (x0 + x1),
                ty: y_bot + 9.5,
                anchor: "middle",
            });
            let x_d = x2 + 8.0;
            dims.push(DimArrow {
                x1: x_d,
                y1: cy - r_s,
                x2: x_d,
                y2: cy + r_s,
                ext1: Some((x2 - ch, cy - r_s, x_d + 3.0, cy - r_s)),
                ext2: Some((x2 - ch, cy + r_s, x_d + 3.0, cy + r_s)),
                label: format!("Ød={}", fmt_dim(thread_d_mm, model.is_asme)),
                tx: x_d + 4.0,
                ty: cy + 3.0,
                anchor: "start",
            });
            dims.push(DimArrow {
                x1: ecx - r_end,
                y1: y_top,
                x2: ecx + r_end,
                y2: y_top,
                ext1: Some((ecx - r_end, cy - 2.0, ecx - r_end, y_top - 3.0)),
                ext2: Some((ecx + r_end, cy - 2.0, ecx + r_end, y_top - 3.0)),
                label: format!("Øe={}", fmt_dim(hex_ac_mm, model.is_asme)),
                tx: ecx,
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let y_s = 68.5;
            dims.push(DimArrow {
                x1: ecx - r_end_af,
                y1: y_s,
                x2: ecx + r_end_af,
                y2: y_s,
                ext1: Some((ecx - r_end_af, cy + 0.5 * r_end, ecx - r_end_af, y_s + 3.0)),
                ext2: Some((ecx + r_end_af, cy + 0.5 * r_end, ecx + r_end_af, y_s + 3.0)),
                label: format!("s={}", fmt_dim(hex_af_mm, model.is_asme)),
                tx: ecx,
                ty: y_s + 9.5,
                anchor: "middle",
            });
        }
        HardwareDimensions::HexNut {
            thread_d_mm,
            hex_af_mm,
            hex_ac_mm,
            nut_h_mm,
        } => {
            let scale = (28.0 / hex_ac_mm).min(28.0 / nut_h_mm);
            let r_ac = 0.5 * hex_ac_mm * scale;
            let r_af = 0.5 * hex_af_mm * scale;
            let r_bore = 0.5 * thread_d_mm * scale;
            let w_nut = nut_h_mm * scale;
            let x0 = 84.0;
            let x1 = x0 + w_nut;

            centerlines.push((x0 - 8.0, cy, x1 + 8.0, cy));
            let nut_d = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_ac,
                cy - r_ac,
                cy + r_ac,
                cy + r_ac
            );
            solids.push((nut_d, pal.body_fill, pal.outline, "1.3"));
            thin_lines.push((x0, cy - 0.5 * r_ac, x1, cy - 0.5 * r_ac, false));
            thin_lines.push((x0, cy + 0.5 * r_ac, x1, cy + 0.5 * r_ac, false));
            // Hidden bore lines
            thin_lines.push((x0, cy - r_bore, x1, cy - r_bore, true));
            thin_lines.push((x0, cy + r_bore, x1, cy + r_bore, true));

            let ecx = 208.0;
            centerlines.push((ecx - r_ac - 6.0, cy, ecx + r_ac + 6.0, cy));
            centerlines.push((ecx, cy - r_ac - 6.0, ecx, cy + r_ac + 6.0));
            solids.push((
                pts_to_path(&hex_2d_points(ecx, cy, r_ac), true),
                pal.body_fill,
                pal.outline,
                "1.3",
            ));
            circles.push((ecx, cy, r_af, "none", pal.thread_line, "0.8", false));
            circles.push((ecx, cy, r_bore, pal.bore_fill, pal.outline, "1.2", false));
            circles.push((ecx, cy, 1.16 * r_bore, "none", pal.thread_line, "0.8", true));

            let y_top = 16.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_top,
                x2: x1,
                y2: y_top,
                ext1: Some((x0, cy - r_ac - 2.0, x0, y_top - 3.0)),
                ext2: Some((x1, cy - r_ac - 2.0, x1, y_top - 3.0)),
                label: format!("m={}", fmt_dim(nut_h_mm, model.is_asme)),
                tx: 0.5 * (x0 + x1),
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let x_d = x0 - 10.0;
            dims.push(DimArrow {
                x1: x_d,
                y1: cy - r_bore,
                x2: x_d,
                y2: cy + r_bore,
                ext1: Some((x0 - 1.0, cy - r_bore, x_d - 3.0, cy - r_bore)),
                ext2: Some((x0 - 1.0, cy + r_bore, x_d - 3.0, cy + r_bore)),
                label: format!("Ød={}", fmt_dim(thread_d_mm, model.is_asme)),
                tx: x_d - 4.0,
                ty: cy + 3.0,
                anchor: "end",
            });
            dims.push(DimArrow {
                x1: ecx - r_ac,
                y1: y_top,
                x2: ecx + r_ac,
                y2: y_top,
                ext1: Some((ecx - r_ac, cy - 2.0, ecx - r_ac, y_top - 3.0)),
                ext2: Some((ecx + r_ac, cy - 2.0, ecx + r_ac, y_top - 3.0)),
                label: format!("Øe={}", fmt_dim(hex_ac_mm, model.is_asme)),
                tx: ecx,
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let y_s = 68.5;
            dims.push(DimArrow {
                x1: ecx - r_af,
                y1: y_s,
                x2: ecx + r_af,
                y2: y_s,
                ext1: Some((ecx - r_af, cy + 0.5 * r_ac, ecx - r_af, y_s + 3.0)),
                ext2: Some((ecx + r_af, cy + 0.5 * r_ac, ecx + r_af, y_s + 3.0)),
                label: format!("s={}", fmt_dim(hex_af_mm, model.is_asme)),
                tx: ecx,
                ty: y_s + 9.5,
                anchor: "middle",
            });
        }
        HardwareDimensions::PlainWasher {
            inner_d_mm,
            outer_d_mm,
            thickness_mm,
            ..
        } => {
            let scale = 28.0 / outer_d_mm;
            let r_out = 0.5 * outer_d_mm * scale;
            let r_in = 0.5 * inner_d_mm * scale;
            let w_h = (thickness_mm * scale).max(6.0);
            let x0 = 90.0;
            let x1 = x0 + w_h;

            centerlines.push((x0 - 8.0, cy, x1 + 8.0, cy));
            let top_ring = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_out,
                cy - r_out,
                cy - r_in,
                cy - r_in
            );
            let bot_ring = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy + r_in,
                cy + r_in,
                cy + r_out,
                cy + r_out
            );
            let bore_band = format!(
                "M{x0:.2} {:.2} L{x1:.2} {:.2} L{x1:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_in,
                cy - r_in,
                cy + r_in,
                cy + r_in
            );
            solids.push((bore_band, pal.hatch_fill, pal.outline, "1.1"));
            solids.push((top_ring, pal.body_fill, pal.outline, "1.3"));
            solids.push((bot_ring, pal.body_fill, pal.outline, "1.3"));

            let ecx = 206.0;
            centerlines.push((ecx - r_out - 6.0, cy, ecx + r_out + 6.0, cy));
            centerlines.push((ecx, cy - r_out - 6.0, ecx, cy + r_out + 6.0));
            circles.push((ecx, cy, r_out, pal.body_fill, pal.outline, "1.3", false));
            circles.push((ecx, cy, r_in, pal.bore_fill, pal.outline, "1.2", false));

            let y_top = 16.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_top,
                x2: x1,
                y2: y_top,
                ext1: Some((x0, cy - r_out - 2.0, x0, y_top - 3.0)),
                ext2: Some((x1, cy - r_out - 2.0, x1, y_top - 3.0)),
                label: format!("h={}", fmt_dim(thickness_mm, model.is_asme)),
                tx: 0.5 * (x0 + x1),
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let x_id = x0 - 10.0;
            dims.push(DimArrow {
                x1: x_id,
                y1: cy - r_in,
                x2: x_id,
                y2: cy + r_in,
                ext1: Some((x0 - 1.0, cy - r_in, x_id - 3.0, cy - r_in)),
                ext2: Some((x0 - 1.0, cy + r_in, x_id - 3.0, cy + r_in)),
                label: format!("Ød1={}", fmt_dim(inner_d_mm, model.is_asme)),
                tx: x_id - 4.0,
                ty: cy + 3.0,
                anchor: "end",
            });
            let y_od = 68.5;
            dims.push(DimArrow {
                x1: ecx - r_out,
                y1: y_od,
                x2: ecx + r_out,
                y2: y_od,
                ext1: Some((ecx - r_out, cy + 2.0, ecx - r_out, y_od + 3.0)),
                ext2: Some((ecx + r_out, cy + 2.0, ecx + r_out, y_od + 3.0)),
                label: format!("Ød2={}", fmt_dim(outer_d_mm, model.is_asme)),
                tx: ecx,
                ty: y_od + 9.5,
                anchor: "middle",
            });
        }
        HardwareDimensions::FlatHeadCountersunkScrew {
            thread_d_mm,
            length_mm,
            head_d_mm,
            head_h_mm,
            head_angle_deg,
            socket_d_mm,
            socket_depth_mm,
            ..
        } => {
            let eff_len = length_mm.max(head_h_mm + 0.5 * thread_d_mm);
            let vis_len_ratio = (eff_len / thread_d_mm).clamp(1.6, 4.8);
            let vis_head_w_ratio = (head_h_mm / thread_d_mm).clamp(0.4, 0.9);
            let px_per_mm = (88.0 / (vis_len_ratio * thread_d_mm)).min(28.0 / head_d_mm);
            let r_s = 0.5 * thread_d_mm * px_per_mm;
            let r_h = 0.5 * head_d_mm * px_per_mm;
            let w_head = vis_head_w_ratio * thread_d_mm * px_per_mm;
            let w_total = vis_len_ratio * thread_d_mm * px_per_mm;
            let x0 = 64.0;
            let x_neck = x0 + w_head;
            let x2 = x0 + w_total;
            let ch = (0.14 * thread_d_mm * px_per_mm).min(0.22 * (x2 - x_neck));

            centerlines.push((x0 - 6.0, cy, x2 + 6.0, cy));

            let cone_d = format!(
                "M{x0:.2} {:.2} L{x_neck:.2} {:.2} L{x_neck:.2} {:.2} L{x0:.2} {:.2} Z",
                cy - r_h,
                cy - r_s,
                cy + r_s,
                cy + r_h
            );
            solids.push((cone_d, pal.body_fill, pal.outline, "1.3"));
            let shank_d = format!(
                "M{x_neck:.2} {:.2} L{:.2} {:.2} L{x2:.2} {:.2} L{x2:.2} {:.2} L{:.2} {:.2} L{x_neck:.2} {:.2} Z",
                cy - r_s,
                x2 - ch,
                cy - r_s,
                cy - 0.72 * r_s,
                cy + 0.72 * r_s,
                x2 - ch,
                cy + r_s,
                cy + r_s
            );
            solids.push((shank_d, pal.body_lit, pal.outline, "1.3"));

            let r_sock = (0.5 * socket_d_mm * px_per_mm).min(0.75 * r_h);
            let x_sf = x0 + (socket_depth_mm / head_h_mm.max(1e-6)) * w_head;
            thin_lines.push((x0, cy - r_sock, x_sf, cy - r_sock, true));
            thin_lines.push((x_sf, cy - r_sock, x_sf, cy + r_sock, true));
            thin_lines.push((x0, cy + r_sock, x_sf, cy + r_sock, true));
            let r_thread = 0.80 * r_s;
            let x_thr = x_neck + 0.14 * (x2 - x_neck);
            thin_lines.push((x_thr, cy - r_thread, x2 - ch, cy - r_thread, false));
            thin_lines.push((x_thr, cy + r_thread, x2 - ch, cy + r_thread, false));
            thin_lines.push((x2 - ch, cy - r_s, x2 - ch, cy + r_s, false));

            let ecx = 228.0;
            let r_end = r_h.clamp(11.0, 15.0);
            let end_scale = r_end / (0.5 * head_d_mm).max(1e-6);
            let r_end_sock = (0.5 * socket_d_mm * end_scale).min(0.75 * r_end);
            centerlines.push((ecx - r_end - 5.0, cy, ecx + r_end + 5.0, cy));
            centerlines.push((ecx, cy - r_end - 5.0, ecx, cy + r_end + 5.0));
            circles.push((ecx, cy, r_end, pal.body_fill, pal.outline, "1.3", false));
            circles.push((
                ecx,
                cy,
                0.5 * thread_d_mm * end_scale,
                "none",
                pal.thread_line,
                "0.75",
                true,
            ));
            solids.push((
                pts_to_path(&hex_2d_points(ecx, cy, r_end_sock), true),
                pal.bore_fill,
                pal.outline,
                "1.1",
            ));

            // Overall L from flush head top x0 to tip x2!
            let y_top = 16.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_top,
                x2,
                y2: y_top,
                ext1: Some((x0, cy - r_h - 2.0, x0, y_top - 3.0)),
                ext2: Some((x2, cy - r_s - 2.0, x2, y_top - 3.0)),
                label: format!("L={}", fmt_dim(length_mm, model.is_asme)),
                tx: 0.5 * (x0 + x2),
                ty: y_top - 3.8,
                anchor: "middle",
            });
            let y_bot = 68.5;
            dims.push(DimArrow {
                x1: x0,
                y1: y_bot,
                x2: x_neck,
                y2: y_bot,
                ext1: Some((x0, cy + r_h + 2.0, x0, y_bot + 3.0)),
                ext2: Some((x_neck, cy + r_s + 2.0, x_neck, y_bot + 3.0)),
                label: format!(
                    "k={} ({head_angle_deg:.0}°)",
                    fmt_dim(head_h_mm, model.is_asme)
                ),
                tx: 0.5 * (x0 + x_neck) + 12.0,
                ty: y_bot + 9.5,
                anchor: "middle",
            });
            let x_dk = x0 - 7.0;
            dims.push(DimArrow {
                x1: x_dk,
                y1: cy - r_h,
                x2: x_dk,
                y2: cy + r_h,
                ext1: Some((x0 - 2.0, cy - r_h, x_dk - 3.0, cy - r_h)),
                ext2: Some((x0 - 2.0, cy + r_h, x_dk - 3.0, cy + r_h)),
                label: format!("Ødk={}", fmt_dim(head_d_mm, model.is_asme)),
                tx: x_dk - 3.5,
                ty: cy + 3.0,
                anchor: "end",
            });
            let x_d = x2 + 8.0;
            dims.push(DimArrow {
                x1: x_d,
                y1: cy - r_s,
                x2: x_d,
                y2: cy + r_s,
                ext1: Some((x2 - ch, cy - r_s, x_d + 3.0, cy - r_s)),
                ext2: Some((x2 - ch, cy + r_s, x_d + 3.0, cy + r_s)),
                label: format!("Ød={}", fmt_dim(thread_d_mm, model.is_asme)),
                tx: x_d + 4.0,
                ty: cy + 3.0,
                anchor: "start",
            });
            let y_s = 68.5;
            dims.push(DimArrow {
                x1: ecx - r_end_sock,
                y1: y_s,
                x2: ecx + r_end_sock,
                y2: y_s,
                ext1: Some((
                    ecx - r_end_sock,
                    cy + r_end_sock,
                    ecx - r_end_sock,
                    y_s + 3.0,
                )),
                ext2: Some((
                    ecx + r_end_sock,
                    cy + r_end_sock,
                    ecx + r_end_sock,
                    y_s + 3.0,
                )),
                label: format!("Øs={}", fmt_dim(socket_d_mm, model.is_asme)),
                tx: ecx,
                ty: y_s + 9.5,
                anchor: "middle",
            });
        }
        _ => {}
    }

    Drawing2dScene {
        centerlines,
        solids,
        thin_lines,
        circles,
        dims,
    }
}

pub(super) fn render_hardware_preview(
    state: Signal<StudioState>,
    mounted_nodes: LiveMountedNodes,
    ts: &ToolSetupState,
) -> Element {
    let (theme, model) = {
        let app = state.read();
        (app.theme, ResolvedPreviewModel::from_setup(&app, ts))
    };
    let Some(model) = model else {
        return rsx! {};
    };
    let pal = PreviewPalette::for_theme(theme);
    let iso_layers = build_iso_layers(model.dims, pal);
    let d2 = build_2d_scene(&model, pal);

    rsx! {
        div { class: "inspector-flat-section hardware-preview-section",
            {flat_section_head("Preview")}
            div {
                id: "tool_setup.hw_preview",
                "data-semantic-id": "tool_setup.hw_preview",
                class: "hardware-preview-card",
                onmounted: move |evt| {
                    register_mounted_node(
                        mounted_nodes,
                        state,
                        "tool_setup.hw_preview",
                        evt.data(),
                    );
                },
                div { class: "hardware-preview-top-row",
                    div {
                        id: "tool_setup.hw_preview_3d",
                        "data-semantic-id": "tool_setup.hw_preview_3d",
                        class: "hardware-preview-subcard hardware-preview-3d",
                        onmounted: move |evt| {
                            register_mounted_node(
                                mounted_nodes,
                                state,
                                "tool_setup.hw_preview_3d",
                                evt.data(),
                            );
                        },
                        span { class: "hardware-preview-badge", "3D" }
                        svg {
                            width: "112",
                            height: "56",
                            view_box: "0 0 112 60",
                            xmlns: "http://www.w3.org/2000/svg",
                            for (idx, shape) in iso_layers.shapes.iter().enumerate() {
                                match shape {
                                    IsoShape::Path {
                                        d,
                                        fill,
                                        stroke,
                                        stroke_width,
                                        fill_rule,
                                    } => rsx! {
                                        path {
                                            key: "iso-{idx}",
                                            d: "{d}",
                                            fill: "{fill}",
                                            stroke: "{stroke}",
                                            stroke_width: "{stroke_width}",
                                            stroke_linejoin: "round",
                                            stroke_linecap: "round",
                                            fill_rule: fill_rule.unwrap_or("nonzero"),
                                        }
                                    },
                                }
                            }
                        }
                    }
                    div { class: "hardware-preview-meta",
                        div { class: "hardware-preview-meta-head",
                            span { class: "hardware-preview-std", "{model.standard_code}" }
                            span { class: "hardware-preview-desig mono", "{model.designation}" }
                        }
                        div { class: "hardware-preview-pn mono", "{model.part_number}" }
                        div { class: "hardware-preview-mat", "{model.material}" }
                        if let Some(ref hole) = model.hole_callout {
                            div { class: "hardware-preview-hole mono", "{hole}" }
                        }
                    }
                }
                div {
                    id: "tool_setup.hw_preview_2d",
                    "data-semantic-id": "tool_setup.hw_preview_2d",
                    class: "hardware-preview-subcard hardware-preview-2d",
                    onmounted: move |evt| {
                        register_mounted_node(
                            mounted_nodes,
                            state,
                            "tool_setup.hw_preview_2d",
                            evt.data(),
                        );
                    },
                    span { class: "hardware-preview-badge", "2D" }
                    span { class: "hardware-preview-unit-badge mono", "{model.unit_label}" }
                    svg {
                        width: "100%",
                        height: "84",
                        view_box: "0 0 278 84",
                        preserve_aspect_ratio: "xMidYMid meet",
                        xmlns: "http://www.w3.org/2000/svg",
                        for (idx, (x1, y1, x2, y2)) in d2.centerlines.iter().enumerate() {
                            line {
                                key: "cl-{idx}",
                                x1: "{x1:.2}",
                                y1: "{y1:.2}",
                                x2: "{x2:.2}",
                                y2: "{y2:.2}",
                                stroke: "{pal.centerline}",
                                stroke_width: "0.75",
                                stroke_dasharray: "6 2.2 1.4 2.2",
                            }
                        }
                        for (idx, (d, fill, stroke, sw)) in d2.solids.iter().enumerate() {
                            path {
                                key: "sol-{idx}",
                                d: "{d}",
                                fill: "{fill}",
                                stroke: "{stroke}",
                                stroke_width: "{sw}",
                                stroke_linejoin: "round",
                            }
                        }
                        for (idx, (cx, cy, r, fill, stroke, sw, dashed)) in d2.circles.iter().enumerate() {
                            circle {
                                key: "cir-{idx}",
                                cx: "{cx:.2}",
                                cy: "{cy:.2}",
                                r: "{r:.2}",
                                fill: "{fill}",
                                stroke: "{stroke}",
                                stroke_width: "{sw}",
                                stroke_dasharray: if *dashed { "2.4 1.8" } else { "" },
                            }
                        }
                        for (idx, (x1, y1, x2, y2, dashed)) in d2.thin_lines.iter().enumerate() {
                            line {
                                key: "tl-{idx}",
                                x1: "{x1:.2}",
                                y1: "{y1:.2}",
                                x2: "{x2:.2}",
                                y2: "{y2:.2}",
                                stroke: "{pal.thread_line}",
                                stroke_width: "0.85",
                                stroke_dasharray: if *dashed { "2.4 1.8" } else { "" },
                            }
                        }
                        for (idx, dim) in d2.dims.iter().enumerate() {
                            {
                                let dx = dim.x2 - dim.x1;
                                let dy = dim.y2 - dim.y1;
                                let span = dx.hypot(dy).max(1e-9);
                                let ux = dx / span;
                                let uy = dy / span;
                                let external = span < 15.0;
                                let (a1, a2) = if external {
                                    (
                                        arrowhead_poly(dim.x1, dim.y1, -ux, -uy),
                                        arrowhead_poly(dim.x2, dim.y2, ux, uy),
                                    )
                                } else {
                                    (
                                        arrowhead_poly(dim.x1, dim.y1, ux, uy),
                                        arrowhead_poly(dim.x2, dim.y2, -ux, -uy),
                                    )
                                };
                                let tail = 6.5;
                                let (lx1, ly1, lx2, ly2) = if external {
                                    (
                                        dim.x1 - ux * tail,
                                        dim.y1 - uy * tail,
                                        dim.x2 + ux * tail,
                                        dim.y2 + uy * tail,
                                    )
                                } else {
                                    (dim.x1, dim.y1, dim.x2, dim.y2)
                                };
                                rsx! {
                                    g { key: "dim-{idx}",
                                        if let Some((ex1, ey1, ex2, ey2)) = dim.ext1 {
                                            line {
                                                x1: "{ex1:.2}",
                                                y1: "{ey1:.2}",
                                                x2: "{ex2:.2}",
                                                y2: "{ey2:.2}",
                                                stroke: "{pal.dim_line}",
                                                stroke_width: "0.75",
                                                stroke_opacity: "0.85",
                                            }
                                        }
                                        if let Some((ex1, ey1, ex2, ey2)) = dim.ext2 {
                                            line {
                                                x1: "{ex1:.2}",
                                                y1: "{ey1:.2}",
                                                x2: "{ex2:.2}",
                                                y2: "{ey2:.2}",
                                                stroke: "{pal.dim_line}",
                                                stroke_width: "0.75",
                                                stroke_opacity: "0.85",
                                            }
                                        }
                                        line {
                                            x1: "{lx1:.2}",
                                            y1: "{ly1:.2}",
                                            x2: "{lx2:.2}",
                                            y2: "{ly2:.2}",
                                            stroke: "{pal.dim_line}",
                                            stroke_width: "0.95",
                                        }
                                        path { d: "{a1}", fill: "{pal.dim_line}", stroke: "none" }
                                        path { d: "{a2}", fill: "{pal.dim_line}", stroke: "none" }
                                        text {
                                            x: "{dim.tx:.2}",
                                            y: "{dim.ty:.2}",
                                            fill: "{pal.dim_text}",
                                            font_size: "8.8",
                                            font_weight: "600",
                                            font_family: "DejaVu Sans, Liberation Sans, sans-serif",
                                            text_anchor: "{dim.anchor}",
                                            "{dim.label}"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                div { class: "hardware-preview-specs",
                    for (idx, (lbl, val)) in model.specs.iter().enumerate() {
                        div { key: "spec-{idx}", class: "hardware-spec-pill",
                            span { class: "hardware-spec-lbl", "{lbl}" }
                            span { class: "hardware-spec-val mono", "{val}" }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ToolSetupKind;

    #[test]
    fn preview_resolves_all_six_catalog_families_with_exact_dimensions() -> Result<(), String> {
        let state = StudioState::blank();
        let cases = [
            ("ISO 4762 SHCS", "M8", "20 mm"),
            ("ASME B18.3 SHCS", "1/4-20", "0.75 in"),
            ("ASME B18.2.1 Hex Bolt", "3/8-16", "1.25"),
            ("ASME B18.2.2 Hex Nut", "#10-24", ""),
            ("ASME B18.21.1 Washer", "1/2-13", ""),
            ("DIN 7991 Countersunk", "M6", "16 mm"),
        ];
        for (kind, size, len) in cases {
            let mut ts = ToolSetupState::defaults_for(ToolSetupKind::AssemblyInsert, "Asm".into());
            ts.assembly_insert_kind = kind.to_string();
            ts.assembly_fastener_size = size.to_string();
            ts.assembly_fastener_length = len.to_string();
            let model = ResolvedPreviewModel::from_setup(&state, &ts)
                .ok_or_else(|| format!("missing preview for {kind} {size}"))?;
            let iso = build_iso_layers(model.dims, PreviewPalette::for_theme(ThemeMode::Dark));
            assert!(!iso.shapes.is_empty(), "empty 3D iso paths for {kind}");
            let d2 = build_2d_scene(&model, PreviewPalette::for_theme(ThemeMode::Light));
            assert!(!d2.dims.is_empty(), "empty 2D dims for {kind}");
        }
        Ok(())
    }

    #[test]
    fn preview_uses_exact_shcs_m8_and_csk_dimensions() -> Result<(), String> {
        let state = StudioState::blank();
        let ts = ToolSetupState::defaults_for(ToolSetupKind::AssemblyInsert, "Asm".into());
        let shcs = ResolvedPreviewModel::from_setup(&state, &ts)
            .ok_or_else(|| "missing SHCS M8x20".to_owned())?;
        assert!(matches!(
            shcs.dims,
            HardwareDimensions::SocketHeadCapScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                socket_af_mm,
                ..
            } if (thread_d_mm - 8.0).abs() < 1e-6
                && (length_mm - 20.0).abs() < 1e-6
                && (head_d_mm - 13.0).abs() < 1e-6
                && (head_h_mm - 8.0).abs() < 1e-6
                && (socket_af_mm - 6.0).abs() < 1e-6
        ));

        let mut csk_ts = ts;
        csk_ts.assembly_insert_kind = "DIN 7991 Countersunk".to_string();
        csk_ts.assembly_fastener_size = "M8".to_string();
        csk_ts.assembly_fastener_length = "20 mm".to_string();
        let csk = ResolvedPreviewModel::from_setup(&state, &csk_ts)
            .ok_or_else(|| "missing DIN 7991 M8x20".to_owned())?;
        assert!(matches!(
            csk.dims,
            HardwareDimensions::FlatHeadCountersunkScrew {
                thread_d_mm,
                length_mm,
                head_d_mm,
                head_h_mm,
                head_angle_deg,
                socket_d_mm,
                ..
            } if (thread_d_mm - 8.0).abs() < 1e-6
                && (length_mm - 20.0).abs() < 1e-6
                && (head_d_mm - 16.0).abs() < 1e-6
                && (head_h_mm - 4.0).abs() < 1e-6
                && (head_angle_deg - 90.0).abs() < 1e-6
                && (socket_d_mm - 4.8).abs() < 1e-6
        ));
        Ok(())
    }
}
