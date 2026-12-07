//! GPU vertex record definitions, `wgpu` vertex buffer layouts, and CPU-side geometry
//! builders for analytical section caps and 2D/3D viewport overlays.

use std::collections::BTreeMap;
use std::mem::offset_of;

use bytemuck::{Pod, Zeroable};

use crate::camera::{dot3, normalize_or, orthonormal_basis, sub3};
use crate::overlay::{OverlayPrimitive, OverlayScene};
use crate::scene::CadScene;
use crate::section::compute_section_cap_segments;
use crate::theme::{ThemeMode, ThemePalette};

/// GPU vertex record uploaded for shaded B-Rep triangle meshes (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuVertex {
    /// RTE-shifted 3D vertex position (`position_world - rte_origin`).
    pub position: [f32; 3],
    /// Outward surface normal.
    pub normal: [f32; 3],
    /// Owning [`calibr_model::BodyId`] raw index.
    pub body_id: u32,
    /// Owning [`cadr::brep::FaceId`] raw index.
    pub face_id: u32,
    /// Triangle corner barycentric coordinates (`[1,0,0]`, `[0,1,0]`, `[0,0,1]`).
    pub barycentric: [f32; 3],
    /// Optional normalized per-vertex FEA scalar in `[0.0, 1.0]` (`-1.0` when inactive).
    pub scalar_t: f32,
}

const _: () = assert!(std::mem::size_of::<GpuVertex>() == 48);

/// GPU line vertex record uploaded for sharp B-Rep crease and boundary edges (`12` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuEdgeVertex {
    /// RTE-shifted 3D edge polyline position (`position_world - rte_origin`).
    pub position: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<GpuEdgeVertex>() == 12);

/// GPU vertex record uploaded for analytical section cap fills and perimeter outlines (`56` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSectionCapVertex {
    /// RTE-shifted 3D position on the section plane.
    pub position: [f32; 3],
    /// Unit outward section plane normal.
    pub normal: [f32; 3],
    /// Plane-local `(u, v)` coordinates in world mm for deterministic ±45° hatching.
    pub uv_plane: [f32; 2],
    /// Cap fill or perimeter outline RGBA color.
    pub color: [f32; 4],
    /// Section plane slot index (`0..6`).
    pub plane_idx: u32,
    /// Diagonal hatch stripe pitch in mm.
    pub hatch_pitch: f32,
}

const _: () = assert!(std::mem::size_of::<GpuSectionCapVertex>() == 56);

/// GPU vertex record for 3D RTE colored overlay lines (sketch curves, measure probes, load arrows) (`28` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuOverlayVertex3d {
    /// RTE-shifted 3D world position.
    pub position: [f32; 3],
    /// Normalized sRGB RGBA line color.
    pub color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuOverlayVertex3d>() == 28);

/// GPU vertex record for 2D logical-pixel HUD quads and overlay lines (`28` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuOverlayVertex2d {
    /// Position in logical viewport pixels (`[x, y]`, origin top-left).
    pub pos_px: [f32; 2],
    /// Normalized sRGB RGBA color.
    pub color: [f32; 4],
    /// Colormap ramp coordinate in `[0.0, 1.0]` for colorbar quads, or `-1.0` for solid color.
    pub scalar_t: f32,
}

const _: () = assert!(std::mem::size_of::<GpuOverlayVertex2d>() == 28);

/// 3D world-space colored line segment for GPU overlay rendering (sketch/measure/load arrows).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuOverlayLine3d {
    /// World-space start point in mm.
    pub start: [f64; 3],
    /// World-space end point in mm.
    pub end: [f64; 3],
    /// Normalized sRGB RGBA color.
    pub color: [f32; 4],
}

pub(crate) const SURFACE_VERTEX_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, normal) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: offset_of!(GpuVertex, body_id) as u64,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: offset_of!(GpuVertex, face_id) as u64,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuVertex, barycentric) as u64,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: offset_of!(GpuVertex, scalar_t) as u64,
        shader_location: 5,
    },
];

pub(crate) const EDGE_VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x3,
    offset: offset_of!(GpuEdgeVertex, position) as u64,
    shader_location: 0,
}];

pub(crate) const SECTION_CAP_VERTEX_ATTRS: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuSectionCapVertex, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuSectionCapVertex, normal) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: offset_of!(GpuSectionCapVertex, uv_plane) as u64,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: offset_of!(GpuSectionCapVertex, color) as u64,
        shader_location: 3,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: offset_of!(GpuSectionCapVertex, plane_idx) as u64,
        shader_location: 4,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: offset_of!(GpuSectionCapVertex, hatch_pitch) as u64,
        shader_location: 5,
    },
];

pub(crate) const OVERLAY_3D_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuOverlayVertex3d, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: offset_of!(GpuOverlayVertex3d, color) as u64,
        shader_location: 1,
    },
];

pub(crate) const OVERLAY_2D_VERTEX_ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: offset_of!(GpuOverlayVertex2d, pos_px) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: offset_of!(GpuOverlayVertex2d, color) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: offset_of!(GpuOverlayVertex2d, scalar_t) as u64,
        shader_location: 2,
    },
];

/// Builds triangulated analytical section cap geometry and crisp perimeter outline line vertices
/// for all active section planes in `scene`.
#[must_use]
pub fn build_section_cap_geometry(
    scene: &CadScene,
    rte_origin: [f64; 3],
    theme: ThemeMode,
) -> (Vec<GpuSectionCapVertex>, Vec<GpuSectionCapVertex>) {
    let active_planes = scene.section.active_planes();
    if active_planes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let palette = ThemePalette::for_mode(theme);
    let mut cap_tris = Vec::new();
    let mut outline_lines = Vec::new();

    for (plane_idx, plane) in active_planes.iter().enumerate() {
        let plane_n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
        let (u_ax, v_ax) = orthonormal_basis(plane_n);
        let base_rgb = plane.cap_color.unwrap_or([
            palette.section_cap[0],
            palette.section_cap[1],
            palette.section_cap[2],
        ]);
        let cap_color = [base_rgb[0], base_rgb[1], base_rgb[2], 1.0];
        let outline_color = [
            palette.crease[0],
            palette.crease[1],
            palette.crease[2],
            0.96,
        ];
        let n_f32 = [plane_n[0] as f32, plane_n[1] as f32, plane_n[2] as f32];
        let p_idx_u32 = plane_idx as u32;

        for body in scene.bodies.values() {
            if !body.visible || (scene.section.exclude_fasteners && body.is_fastener) {
                continue;
            }
            let segs = compute_section_cap_segments(&body.mesh, plane);
            if segs.is_empty() {
                continue;
            }

            let project_uv = |p: [f64; 3]| -> [f64; 2] {
                let rel = sub3(p, plane.origin);
                [dot3(rel, u_ax), dot3(rel, v_ax)]
            };

            let mut min_u = f64::INFINITY;
            let mut max_u = f64::NEG_INFINITY;
            for &(a, b) in &segs {
                let ua = project_uv(a);
                let ub = project_uv(b);
                min_u = min_u.min(ua[0]).min(ub[0]);
                max_u = max_u.max(ua[0]).max(ub[0]);
            }
            let hatch_pitch = (((max_u - min_u).abs() / 18.0).max(0.5)) as f32;

            // Emit crisp perimeter outline segments for this body/plane cut.
            for &(a, b) in &segs {
                let ua = project_uv(a);
                let ub = project_uv(b);
                outline_lines.push(GpuSectionCapVertex {
                    position: [
                        (a[0] - rte_origin[0]) as f32,
                        (a[1] - rte_origin[1]) as f32,
                        (a[2] - rte_origin[2]) as f32,
                    ],
                    normal: n_f32,
                    uv_plane: [ua[0] as f32, ua[1] as f32],
                    color: outline_color,
                    plane_idx: p_idx_u32,
                    hatch_pitch,
                });
                outline_lines.push(GpuSectionCapVertex {
                    position: [
                        (b[0] - rte_origin[0]) as f32,
                        (b[1] - rte_origin[1]) as f32,
                        (b[2] - rte_origin[2]) as f32,
                    ],
                    normal: n_f32,
                    uv_plane: [ub[0] as f32, ub[1] as f32],
                    color: outline_color,
                    plane_idx: p_idx_u32,
                    hatch_pitch,
                });
            }

            if !scene.section.show_caps {
                continue;
            }

            // Chain directed boundary segments into closed loops and ear-clip triangulate.
            let loops = chain_directed_segments(&segs);
            for lp in loops {
                if lp.len() < 3 {
                    continue;
                }
                let uv_pts: Vec<[f64; 2]> = lp.iter().map(|&p| project_uv(p)).collect();
                let tri_indices = ear_clip_polygon_2d(&uv_pts);
                for [i0, i1, i2] in tri_indices {
                    for idx in [i0, i1, i2] {
                        let p = lp[idx];
                        let uv = uv_pts[idx];
                        cap_tris.push(GpuSectionCapVertex {
                            position: [
                                (p[0] - rte_origin[0]) as f32,
                                (p[1] - rte_origin[1]) as f32,
                                (p[2] - rte_origin[2]) as f32,
                            ],
                            normal: n_f32,
                            uv_plane: [uv[0] as f32, uv[1] as f32],
                            color: cap_color,
                            plane_idx: p_idx_u32,
                            hatch_pitch,
                        });
                    }
                }
            }
        }
    }

    (cap_tris, outline_lines)
}

/// Builds 2D GPU HUD quad triangles and line segments for the optional FEA scalar colorbar
/// legend and any active [`OverlayScene`] primitives.
#[must_use]
pub fn build_overlay_2d_geometry(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    width: u32,
    height: u32,
    theme: ThemeMode,
) -> (Vec<GpuOverlayVertex2d>, Vec<GpuOverlayVertex2d>) {
    let mut quads = Vec::new();
    let mut lines = Vec::new();

    // 1. Retained 2D overlay primitives (sketch lines, polylines, circles, callout witness lines).
    if let Some(ov) = overlay {
        for prim in &ov.primitives {
            match prim {
                OverlayPrimitive::Line {
                    start, end, color, ..
                } => {
                    push_2d_line(&mut lines, *start, *end, *color);
                }
                OverlayPrimitive::Polyline {
                    points,
                    closed,
                    color,
                    ..
                } => {
                    for pair in points.windows(2) {
                        push_2d_line(&mut lines, pair[0], pair[1], *color);
                    }
                    if *closed
                        && points.len() >= 2
                        && let (Some(&first), Some(&last)) = (points.first(), points.last())
                    {
                        push_2d_line(&mut lines, last, first, *color);
                    }
                }
                OverlayPrimitive::Circle {
                    center,
                    radius,
                    color,
                    filled,
                    ..
                } => {
                    let segs = 24usize;
                    let r = radius.max(1.0);
                    for k in 0..segs {
                        let a0 = (k as f32) * std::f32::consts::TAU / (segs as f32);
                        let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                        let p0 = [center[0] + r * a0.cos(), center[1] + r * a0.sin()];
                        let p1 = [center[0] + r * a1.cos(), center[1] + r * a1.sin()];
                        if *filled {
                            quads.push(GpuOverlayVertex2d {
                                pos_px: *center,
                                color: *color,
                                scalar_t: -1.0,
                            });
                            quads.push(GpuOverlayVertex2d {
                                pos_px: p0,
                                color: *color,
                                scalar_t: -1.0,
                            });
                            quads.push(GpuOverlayVertex2d {
                                pos_px: p1,
                                color: *color,
                                scalar_t: -1.0,
                            });
                        } else {
                            push_2d_line(&mut lines, p0, p1, *color);
                        }
                    }
                }
                OverlayPrimitive::PolygonFill { outer, color, .. } => {
                    if outer.len() >= 3 {
                        let uv: Vec<[f64; 2]> = outer
                            .iter()
                            .map(|p| [f64::from(p[0]), f64::from(p[1])])
                            .collect();
                        for [i0, i1, i2] in ear_clip_polygon_2d(&uv) {
                            for idx in [i0, i1, i2] {
                                quads.push(GpuOverlayVertex2d {
                                    pos_px: outer[idx],
                                    color: *color,
                                    scalar_t: -1.0,
                                });
                            }
                        }
                    }
                }
                OverlayPrimitive::DimensionCallout {
                    anchor_a,
                    anchor_b,
                    color,
                    ..
                } => {
                    push_2d_line(&mut lines, *anchor_a, *anchor_b, *color);
                }
                OverlayPrimitive::TriadGizmo {
                    origin,
                    x_tip,
                    y_tip,
                    z_tip,
                } => {
                    push_2d_line(&mut lines, *origin, *x_tip, [0.95, 0.25, 0.25, 1.0]);
                    push_2d_line(&mut lines, *origin, *y_tip, [0.22, 0.85, 0.40, 1.0]);
                    push_2d_line(&mut lines, *origin, *z_tip, [0.25, 0.58, 0.98, 1.0]);
                }
                OverlayPrimitive::Badge { pos, color, .. } => {
                    let r = 6.0_f32;
                    push_2d_rect_quad(
                        &mut quads,
                        pos[0] - r,
                        pos[1] - r,
                        pos[0] + r,
                        pos[1] + r,
                        [color[0], color[1], color[2], 0.85],
                    );
                }
            }
        }
    }

    // 2. 2D HUD FEA Scalar Colorbar Legend card and smooth colormap gradient quad.
    if let Some(legend) = scene.scalar_legend.as_ref() {
        let logical_w = width as f32;
        let logical_h = height as f32;
        if logical_w >= 200.0 && logical_h >= 240.0 {
            let card_w = 154.0_f32;
            let card_h = if legend.safety_factor.is_some() {
                264.0_f32
            } else {
                238.0_f32
            };
            let x0 = (logical_w - card_w - 14.0).max(10.0);
            let y0 = if scene.show_viewcube { 102.0 } else { 48.0 };
            let x1 = x0 + card_w;
            let y1 = (y0 + card_h).min(logical_h - 14.0);
            if y1 - y0 >= 150.0 {
                let (bg_col, border_col, muted_col) = match theme {
                    ThemeMode::Dark => (
                        [0.09_f32, 0.11, 0.14, 0.90],
                        [0.24_f32, 0.28, 0.34, 0.95],
                        [0.64_f32, 0.69, 0.76, 1.0],
                    ),
                    ThemeMode::Light => (
                        [0.98_f32, 0.98, 0.99, 0.94],
                        [0.72_f32, 0.76, 0.82, 0.95],
                        [0.36_f32, 0.42, 0.50, 1.0],
                    ),
                };

                // Card background & crisp border.
                push_2d_rect_quad(&mut quads, x0, y0, x1, y1, bg_col);
                push_2d_rect_outline(&mut lines, x0, y0, x1, y1, border_col);

                // Smooth vertical FEA colormap gradient quad (t = 1.0 top -> 0.0 bottom).
                let bar_x0 = x0 + 12.0;
                let bar_x1 = bar_x0 + 22.0;
                let bar_y0 = y0 + 28.0;
                let bar_y1 = y1
                    - if legend.safety_factor.is_some() {
                        38.0
                    } else {
                        14.0
                    };
                let bar_h = (bar_y1 - bar_y0).max(40.0);
                let white = [1.0_f32, 1.0, 1.0, 1.0];
                let tl = GpuOverlayVertex2d {
                    pos_px: [bar_x0, bar_y0],
                    color: white,
                    scalar_t: 1.0,
                };
                let tr = GpuOverlayVertex2d {
                    pos_px: [bar_x1, bar_y0],
                    color: white,
                    scalar_t: 1.0,
                };
                let br = GpuOverlayVertex2d {
                    pos_px: [bar_x1, bar_y1],
                    color: white,
                    scalar_t: 0.0,
                };
                let bl = GpuOverlayVertex2d {
                    pos_px: [bar_x0, bar_y1],
                    color: white,
                    scalar_t: 0.0,
                };
                quads.extend_from_slice(&[tl, tr, br, tl, br, bl]);
                push_2d_rect_outline(&mut lines, bar_x0, bar_y0, bar_x1, bar_y1, border_col);

                // 5 tick marks along the right edge of the gradient bar.
                for i in 0..=4 {
                    let frac = (i as f32) / 4.0;
                    let ty = bar_y0 + frac * bar_h;
                    push_2d_line(&mut lines, [bar_x1, ty], [bar_x1 + 4.0, ty], muted_col);
                }

                // Optional SF badge card at bottom.
                if legend.safety_factor.is_some() {
                    let badge_y0 = bar_y1 + 10.0;
                    let badge_y1 = badge_y0 + 20.0;
                    push_2d_rect_quad(
                        &mut quads,
                        x0 + 8.0,
                        badge_y0,
                        x1 - 8.0,
                        badge_y1,
                        [0.10, 0.42, 0.26, 0.85],
                    );
                    push_2d_rect_outline(
                        &mut lines,
                        x0 + 8.0,
                        badge_y0,
                        x1 - 8.0,
                        badge_y1,
                        [0.24, 0.82, 0.52, 0.95],
                    );
                }
            }
        }
    }

    (quads, lines)
}

fn push_2d_line(lines: &mut Vec<GpuOverlayVertex2d>, a: [f32; 2], b: [f32; 2], color: [f32; 4]) {
    lines.push(GpuOverlayVertex2d {
        pos_px: a,
        color,
        scalar_t: -1.0,
    });
    lines.push(GpuOverlayVertex2d {
        pos_px: b,
        color,
        scalar_t: -1.0,
    });
}

fn push_2d_rect_quad(
    quads: &mut Vec<GpuOverlayVertex2d>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
) {
    let tl = GpuOverlayVertex2d {
        pos_px: [x0, y0],
        color,
        scalar_t: -1.0,
    };
    let tr = GpuOverlayVertex2d {
        pos_px: [x1, y0],
        color,
        scalar_t: -1.0,
    };
    let br = GpuOverlayVertex2d {
        pos_px: [x1, y1],
        color,
        scalar_t: -1.0,
    };
    let bl = GpuOverlayVertex2d {
        pos_px: [x0, y1],
        color,
        scalar_t: -1.0,
    };
    quads.extend_from_slice(&[tl, tr, br, tl, br, bl]);
}

fn push_2d_rect_outline(
    lines: &mut Vec<GpuOverlayVertex2d>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
) {
    push_2d_line(lines, [x0, y0], [x1, y0], color);
    push_2d_line(lines, [x1, y0], [x1, y1], color);
    push_2d_line(lines, [x1, y1], [x0, y1], color);
    push_2d_line(lines, [x0, y1], [x0, y0], color);
}

fn quantize_pt3(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * 1e6).round() as i64,
        (p[1] * 1e6).round() as i64,
        (p[2] * 1e6).round() as i64,
    ]
}

type DirectedCapEdge = ([i64; 3], [f64; 3], usize);

fn chain_directed_segments(segs: &[([f64; 3], [f64; 3])]) -> Vec<Vec<[f64; 3]>> {
    let mut adj: BTreeMap<[i64; 3], Vec<DirectedCapEdge>> = BTreeMap::new();
    for (idx, &(a, b)) in segs.iter().enumerate() {
        let ka = quantize_pt3(a);
        let kb = quantize_pt3(b);
        if ka != kb {
            adj.entry(ka).or_default().push((kb, b, idx));
        }
    }

    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();
    for (start_idx, &(a, b)) in segs.iter().enumerate() {
        if used[start_idx] {
            continue;
        }
        let start_k = quantize_pt3(a);
        let mut curr_k = quantize_pt3(b);
        used[start_idx] = true;
        let mut pts = vec![a, b];

        while curr_k != start_k {
            let next_edge = adj
                .get(&curr_k)
                .and_then(|edges| edges.iter().find(|&&(_, _, e_idx)| !used[e_idx]).copied());
            let Some((next_k, next_pt, e_idx)) = next_edge else {
                break;
            };
            used[e_idx] = true;
            if next_k == start_k {
                curr_k = next_k;
                break;
            }
            pts.push(next_pt);
            curr_k = next_k;
        }

        if curr_k == start_k && pts.len() >= 3 {
            loops.push(pts);
        }
    }
    loops
}

fn ear_clip_polygon_2d(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    // Compute signed area to determine winding order.
    let mut area2 = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = area2 >= 0.0;

    let mut rem: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 4;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let i_prev = rem[(i + m - 1) % m];
            let i_curr = rem[i];
            let i_next = rem[(i + 1) % m];
            let a = pts[i_prev];
            let b = pts[i_curr];
            let c = pts[i_next];

            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let is_convex = if ccw { cross > 1e-12 } else { cross < -1e-12 };
            if !is_convex {
                continue;
            }

            let mut has_inside = false;
            for &idx in &rem {
                if idx == i_prev || idx == i_curr || idx == i_next {
                    continue;
                }
                if point_in_tri_2d(pts[idx], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([i_prev, i_curr, i_next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }

    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    } else if rem.len() > 3 {
        // Fallback triangle fan if polygon is degenerate.
        let v0 = rem[0];
        for i in 1..(rem.len() - 1) {
            tris.push([v0, rem[i], rem[i + 1]]);
        }
    }
    tris
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    let has_neg = (c1 < -1e-12) || (c2 < -1e-12) || (c3 < -1e-12);
    let has_pos = (c1 > 1e-12) || (c2 > 1e-12) || (c3 > 1e-12);
    !(has_neg && has_pos)
}
