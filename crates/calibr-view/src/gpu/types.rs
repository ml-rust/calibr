//! GPU vertex record definitions, `wgpu` vertex buffer layouts, and CPU-side geometry
//! builders for analytical section caps and 2D/3D viewport overlays.

use std::collections::BTreeMap;
use std::mem::offset_of;

use bytemuck::{Pod, Zeroable};

use crate::camera::{
    OrbitCamera, ProjectionMode, dot3, normalize_or, orthonormal_basis, scale3, sub3,
};
use crate::overlay::{OverlayPrimitive, OverlayScene};
use crate::scene::{
    CadScene, FeaPlotMode, FeaPostConfig, OverlayLine3d, ScalarColorbar, eval_fea_scalar_srgb,
};
use crate::section::{
    collect_section_scalar_samples, compute_section_cap_segments, sample_section_scalar_idw,
};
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

/// GPU vertex record for shaded 3D RTE overlay triangle meshes (`40` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuOverlayMeshVertex3d {
    /// RTE-shifted 3D world position.
    pub position: [f32; 3],
    /// Unit surface normal.
    pub normal: [f32; 3],
    /// Normalized sRGB RGBA color.
    pub color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuOverlayMeshVertex3d>() == 40);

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
pub type GpuOverlayLine3d = OverlayLine3d;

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

pub(crate) const OVERLAY_MESH_3D_VERTEX_ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuOverlayMeshVertex3d, position) as u64,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: offset_of!(GpuOverlayMeshVertex3d, normal) as u64,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: offset_of!(GpuOverlayMeshVertex3d, color) as u64,
        shader_location: 2,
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

            let fea_cap_samples = if scene.scalar_legend.is_some()
                || scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety
            {
                body.vertex_scalars
                    .as_deref()
                    .map(|scalars| collect_section_scalar_samples(&body.mesh, scalars, plane))
            } else {
                None
            };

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
                        let v_color = if let Some(samples) = fea_cap_samples.as_deref()
                            && let Some(scalar_val) = sample_section_scalar_idw(p, samples)
                        {
                            let srgb = eval_fea_scalar_srgb(
                                scalar_val,
                                &scene.fea_post,
                                scene.scalar_legend.as_ref(),
                            );
                            [srgb[0], srgb[1], srgb[2], 1.0]
                        } else {
                            cap_color
                        };
                        cap_tris.push(GpuSectionCapVertex {
                            position: [
                                (p[0] - rte_origin[0]) as f32,
                                (p[1] - rte_origin[1]) as f32,
                                (p[2] - rte_origin[2]) as f32,
                            ],
                            normal: n_f32,
                            uv_plane: [uv[0] as f32, uv[1] as f32],
                            color: v_color,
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
/// legend and any active [`OverlayScene`] primitives at `1.0` DPI scale.
#[must_use]
pub fn build_overlay_2d_geometry(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    width: u32,
    height: u32,
    theme: ThemeMode,
) -> (Vec<GpuOverlayVertex2d>, Vec<GpuOverlayVertex2d>) {
    build_overlay_2d_geometry_scaled(scene, overlay, width, height, theme, 1.0)
}

#[inline]
pub(crate) fn sanitize_dpi_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Builds 2D GPU HUD quad triangles and line segments for the optional FEA scalar colorbar
/// legend and any active [`OverlayScene`] primitives, scaling fixed-pixel HUD elements by
/// `dpi_scale` while keeping projected primitive coordinates in physical viewport pixels.
#[must_use]
pub fn build_overlay_2d_geometry_scaled(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) -> (Vec<GpuOverlayVertex2d>, Vec<GpuOverlayVertex2d>) {
    let scale = sanitize_dpi_scale(dpi_scale);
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
                    text_pos,
                    label,
                    color,
                } => {
                    push_2d_line(&mut lines, *anchor_a, *anchor_b, *color);
                    if !label.is_empty() {
                        let font_size_px = 13.0 * scale;
                        let (txt_w, txt_h) =
                            crate::bitmap_font::measure_orlo_mono(label, font_size_px);
                        let pad_x = (0.55 * font_size_px).max(6.0);
                        let pad_y = (0.32 * font_size_px).max(4.0);
                        let x0 = text_pos[0] - pad_x;
                        let y0 = text_pos[1] - pad_y;
                        let x1 = text_pos[0] + txt_w + pad_x;
                        let y1 = text_pos[1] + txt_h + pad_y;
                        let (pill_bg, pill_border, text_col) =
                            crate::theme::callout_pill_colors(theme, *color);
                        push_2d_rect_quad(&mut quads, x0, y0, x1, y1, pill_bg);
                        push_2d_quad_outline(&mut quads, x0, y0, x1, y1, 1.0 * scale, pill_border);
                        push_2d_orlo_text(&mut quads, label, *text_pos, text_col, font_size_px);
                    }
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
                    let r = 6.0_f32 * scale;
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

    // 2. Corner triad, ViewCube wireframe badge, and FEA Scalar Colorbar Legend with 5x7 text.
    append_scene_hud_2d(
        &mut quads,
        scene,
        &scene.camera,
        width,
        height,
        theme,
        scale,
    );

    (quads, lines)
}

/// Builds GPU 3D overlay line vertices (`scene.overlays`) and 2D HUD triangle vertices
/// (corner RGB triad, ViewCube wireframe badge, and vertical `ScalarColorbar` gradient, ticks,
/// and 5x7 bitmap-quad text labels) for `scene` and `camera` at `width x height`.
#[must_use]
pub fn build_scene_overlays_gpu(
    scene: &CadScene,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
) -> (Vec<GpuOverlayVertex3d>, Vec<GpuOverlayVertex2d>) {
    build_scene_overlays_gpu_with_rte(scene, camera, [0.0, 0.0, 0.0], width, height)
}

/// Variant of [`build_scene_overlays_gpu`] shifting 3D overlay coordinates by `rte_origin`.
#[must_use]
pub fn build_scene_overlays_gpu_with_rte(
    scene: &CadScene,
    camera: &OrbitCamera,
    rte_origin: [f64; 3],
    width: u32,
    height: u32,
) -> (Vec<GpuOverlayVertex3d>, Vec<GpuOverlayVertex2d>) {
    let mut verts_3d = Vec::with_capacity(scene.overlays.len() * 2);
    for seg in &scene.overlays {
        verts_3d.push(GpuOverlayVertex3d {
            position: [
                (seg.start[0] - rte_origin[0]) as f32,
                (seg.start[1] - rte_origin[1]) as f32,
                (seg.start[2] - rte_origin[2]) as f32,
            ],
            color: seg.color,
        });
        verts_3d.push(GpuOverlayVertex3d {
            position: [
                (seg.end[0] - rte_origin[0]) as f32,
                (seg.end[1] - rte_origin[1]) as f32,
                (seg.end[2] - rte_origin[2]) as f32,
            ],
            color: seg.color,
        });
    }

    let mut verts_2d = Vec::new();
    if width > 0 && height > 0 {
        append_scene_hud_2d(
            &mut verts_2d,
            scene,
            camera,
            width,
            height,
            scene.theme,
            1.0,
        );
    }

    (verts_3d, verts_2d)
}

fn append_scene_hud_2d(
    quads: &mut Vec<GpuOverlayVertex2d>,
    scene: &CadScene,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) {
    if scene.show_triad {
        append_corner_triad_2d(quads, camera, width, height, theme, dpi_scale);
    }
    if scene.show_viewcube {
        append_viewcube_2d(quads, camera, width, height, theme, dpi_scale);
    }
    if let Some(legend) = scene.scalar_legend.as_ref() {
        append_scalar_colorbar_2d(
            quads,
            legend,
            &scene.fea_post,
            scene.show_viewcube,
            (width, height),
            theme,
            dpi_scale,
        );
    }
}

fn append_corner_triad_2d(
    quads: &mut Vec<GpuOverlayVertex2d>,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) {
    let logical_w = width as f32;
    let logical_h = height as f32;
    if logical_w < 96.0 * dpi_scale || logical_h < 96.0 * dpi_scale {
        return;
    }

    let origin = [46.0_f32 * dpi_scale, logical_h - 46.0 * dpi_scale];
    let axis_len_px = 28.0_f32 * dpi_scale;
    let (s, u, f) = camera.basis();
    let (col_x, col_y, col_z, center_col) = match theme {
        ThemeMode::Dark => (
            [0.95_f32, 0.28, 0.28, 1.0],
            [0.24_f32, 0.85, 0.42, 1.0],
            [0.28_f32, 0.60, 0.98, 1.0],
            [0.85_f32, 0.88, 0.92, 0.95],
        ),
        ThemeMode::Light => (
            [0.80_f32, 0.14, 0.14, 1.0],
            [0.08_f32, 0.52, 0.22, 1.0],
            [0.11_f32, 0.36, 0.82, 1.0],
            [0.20_f32, 0.25, 0.33, 0.95],
        ),
    };

    let raw_axes = [
        ([1.0_f64, 0.0, 0.0], col_x, "X", false),
        ([0.0_f64, 1.0, 0.0], col_y, "Y", false),
        ([0.0_f64, 0.0, 1.0], col_z, "Z", true),
    ];

    type TriadAxis<'a> = (f64, f32, f32, f32, [f32; 4], &'a str);
    let mut axes: Vec<TriadAxis<'_>> = Vec::with_capacity(3);
    for (axis, col, lbl, is_z) in raw_axes {
        let sx = dot3(axis, s) as f32;
        let sy = dot3(axis, u) as f32;
        let dx = sx * axis_len_px;
        let dy = -sy * axis_len_px;
        let proj_len = dx.hypot(dy);
        if is_z && camera.projection == ProjectionMode::Orthographic && proj_len < 4.0 * dpi_scale {
            continue;
        }
        let depth = dot3(axis, scale3(f, -1.0));
        axes.push((depth, dx, dy, proj_len, col, lbl));
    }
    axes.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Center hub quad.
    let hub_r = 2.2 * dpi_scale;
    push_2d_rect_quad(
        quads,
        origin[0] - hub_r,
        origin[1] - hub_r,
        origin[0] + hub_r,
        origin[1] + hub_r,
        center_col,
    );

    for (_, dx, dy, proj_len, col, lbl) in axes {
        let tip = [origin[0] + dx, origin[1] + dy];
        push_2d_stroke_quad(quads, origin, tip, 2.0 * dpi_scale, col);
        let (lx, ly) = if proj_len > 0.5 * dpi_scale {
            let ux = dx / proj_len;
            let uy = dy / proj_len;
            (
                tip[0] + ux * (6.5 * dpi_scale) - 2.5 * dpi_scale,
                tip[1] + uy * (6.5 * dpi_scale) - 3.5 * dpi_scale,
            )
        } else {
            (origin[0] + 5.0 * dpi_scale, origin[1] - 11.0 * dpi_scale)
        };
        push_2d_bitmap_text(quads, lbl, [lx, ly], col, dpi_scale);
    }
}

fn append_viewcube_2d(
    quads: &mut Vec<GpuOverlayVertex2d>,
    camera: &OrbitCamera,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) {
    let size = 76.0_f32 * dpi_scale;
    let margin = 12.0_f32 * dpi_scale;
    let logical_w = width as f32;
    let logical_h = height as f32;
    if logical_w < size + margin * 2.0 || logical_h < size + margin * 2.0 {
        return;
    }

    let cx = logical_w - margin - size * 0.5;
    let cy = margin + size * 0.5;
    let cube_half = 0.28 * size;

    let (s, u, f) = camera.basis();
    let corners_3d = [
        [-1.0_f64, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let pts: [[f32; 2]; 8] = corners_3d.map(|c| {
        let sx = dot3(c, s) as f32;
        let sy = dot3(c, u) as f32;
        [cx + sx * cube_half, cy - sy * cube_half]
    });

    let faces: [([usize; 4], [f64; 3], &str); 6] = [
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], "F"),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0], "B"),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0], "L"),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0], "R"),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], "T"),
        ([3, 2, 1, 0], [0.0, 0.0, -1.0], "D"),
    ];

    let mut visible_faces: Vec<(f64, [usize; 4], &str)> = faces
        .into_iter()
        .filter_map(|(idxs, normal, lbl)| {
            let facing = dot3(normal, scale3(f, -1.0));
            (facing > 0.02).then_some((facing, idxs, lbl))
        })
        .collect();
    visible_faces.sort_by(|a, b| a.0.total_cmp(&b.0));

    let (base_fill, border_col, text_col) = crate::theme::viewcube_colors(theme);

    for (facing, idxs, lbl) in visible_faces {
        let q = [pts[idxs[0]], pts[idxs[1]], pts[idxs[2]], pts[idxs[3]]];
        let shade = 0.72 + 0.28 * (facing as f32);
        let fill_col = [
            base_fill[0] * shade,
            base_fill[1] * shade,
            base_fill[2] * shade,
            0.92,
        ];
        let v = q.map(|pos_px| GpuOverlayVertex2d {
            pos_px,
            color: fill_col,
            scalar_t: -1.0,
        });
        quads.extend_from_slice(&[v[0], v[1], v[2], v[0], v[2], v[3]]);

        for k in 0..4 {
            push_2d_stroke_quad(quads, q[k], q[(k + 1) % 4], 1.1 * dpi_scale, border_col);
        }

        if facing > 0.25 {
            let q_cx = 0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]);
            let q_cy = 0.25 * (q[0][1] + q[1][1] + q[2][1] + q[3][1]);
            push_2d_bitmap_text(
                quads,
                lbl,
                [q_cx - 2.5 * dpi_scale, q_cy - 3.5 * dpi_scale],
                text_col,
                dpi_scale,
            );
        }
    }
}

fn append_scalar_colorbar_2d(
    quads: &mut Vec<GpuOverlayVertex2d>,
    legend: &ScalarColorbar,
    fea_post: &FeaPostConfig,
    has_viewcube: bool,
    vp: (u32, u32),
    theme: ThemeMode,
    dpi_scale: f32,
) {
    let logical_w = vp.0 as f32;
    let logical_h = vp.1 as f32;
    let Some([x0, y0, x1, y1]) = crate::scene::scalar_colorbar_rect(
        legend.safety_factor.is_some(),
        has_viewcube,
        logical_w,
        logical_h,
        dpi_scale,
    ) else {
        return;
    };
    let (bg_col, border_col, fg_col, muted_col) = match theme {
        ThemeMode::Dark => (
            [0.09_f32, 0.11, 0.14, 0.90],
            [0.24_f32, 0.28, 0.34, 0.95],
            [0.92_f32, 0.94, 0.97, 1.0],
            [0.64_f32, 0.69, 0.76, 1.0],
        ),
        ThemeMode::Light => (
            [0.98_f32, 0.98, 0.99, 0.94],
            [0.72_f32, 0.76, 0.82, 0.95],
            [0.10_f32, 0.13, 0.18, 1.0],
            [0.36_f32, 0.42, 0.50, 1.0],
        ),
    };

    // Card background & crisp border.
    push_2d_rect_quad(quads, x0, y0, x1, y1, bg_col);
    push_2d_quad_outline(quads, x0, y0, x1, y1, 1.0 * dpi_scale, border_col);

    // Header text (e.g. "VON MISES (MPa)").
    let header = format!("{} ({})", legend.title, legend.unit);
    push_2d_orlo_text(
        quads,
        &header,
        [x0 + 10.0 * dpi_scale, y0 + 9.0 * dpi_scale],
        fg_col,
        12.0 * dpi_scale,
    );

    // Smooth vertical FEA colormap gradient quad (t = 1.0 top -> 0.0 bottom).
    let bar_x0 = x0 + 12.0 * dpi_scale;
    let bar_x1 = bar_x0 + 22.0 * dpi_scale;
    let bar_y0 = y0 + 32.0 * dpi_scale;
    let bar_y1 = y1
        - (if legend.safety_factor.is_some() {
            42.0
        } else {
            16.0
        }) * dpi_scale;
    let bar_h = (bar_y1 - bar_y0).max(40.0 * dpi_scale);
    let white = [1.0_f32, 1.0, 1.0, 1.0];
    let (top_t, bot_t) = if fea_post.plot_mode == FeaPlotMode::FactorOfSafety {
        let thresh = if fea_post.fos_threshold.is_finite() && fea_post.fos_threshold > 1e-6 {
            fea_post.fos_threshold as f32
        } else {
            1.0_f32
        };
        (
            (legend.max_val / thresh).max(0.0),
            (legend.min_val / thresh).max(0.0),
        )
    } else {
        (1.0_f32, 0.0_f32)
    };
    let tl = GpuOverlayVertex2d {
        pos_px: [bar_x0, bar_y0],
        color: white,
        scalar_t: top_t,
    };
    let tr = GpuOverlayVertex2d {
        pos_px: [bar_x1, bar_y0],
        color: white,
        scalar_t: top_t,
    };
    let br = GpuOverlayVertex2d {
        pos_px: [bar_x1, bar_y1],
        color: white,
        scalar_t: bot_t,
    };
    let bl = GpuOverlayVertex2d {
        pos_px: [bar_x0, bar_y1],
        color: white,
        scalar_t: bot_t,
    };
    quads.extend_from_slice(&[tl, tr, br, tl, br, bl]);
    push_2d_quad_outline(
        quads,
        bar_x0,
        bar_y0,
        bar_x1,
        bar_y1,
        1.0 * dpi_scale,
        border_col,
    );

    // 5 tick marks + numeric values + MAX/MIN badges.
    for i in 0..=4 {
        let frac = (i as f32) / 4.0;
        let ty = bar_y0 + frac * bar_h;
        let val = legend.max_val - frac * (legend.max_val - legend.min_val);
        push_2d_stroke_quad(
            quads,
            [bar_x1, ty],
            [bar_x1 + 4.0 * dpi_scale, ty],
            1.0 * dpi_scale,
            muted_col,
        );

        let tick_lbl = if i == 0 {
            format!("{val:.1} MAX")
        } else if i == 4 {
            format!("{val:.1} MIN")
        } else {
            format!("{val:.1}")
        };
        let (max_col, min_col) = crate::theme::colorbar_extremum_colors(theme);
        let tick_col = if i == 0 {
            max_col
        } else if i == 4 {
            min_col
        } else {
            fg_col
        };
        push_2d_orlo_text(
            quads,
            &tick_lbl,
            [bar_x1 + 9.0 * dpi_scale, ty - 6.0 * dpi_scale],
            tick_col,
            11.5 * dpi_scale,
        );
    }

    // Optional SF badge card + label at bottom.
    if let Some(sf) = legend.safety_factor {
        let badge_y0 = bar_y1 + 10.0 * dpi_scale;
        let badge_y1 = badge_y0 + 24.0 * dpi_scale;
        push_2d_rect_quad(
            quads,
            x0 + 8.0 * dpi_scale,
            badge_y0,
            x1 - 8.0 * dpi_scale,
            badge_y1,
            [0.10, 0.42, 0.26, 0.85],
        );
        push_2d_quad_outline(
            quads,
            x0 + 8.0 * dpi_scale,
            badge_y0,
            x1 - 8.0 * dpi_scale,
            badge_y1,
            1.0 * dpi_scale,
            [0.24, 0.82, 0.52, 0.95],
        );
        let sf_lbl = format!("SF: {sf:.2} PASS");
        push_2d_orlo_text(
            quads,
            &sf_lbl,
            [x0 + 16.0 * dpi_scale, badge_y0 + 5.0 * dpi_scale],
            [0.86, 0.98, 0.90, 1.0],
            11.5 * dpi_scale,
        );
    }
}

fn push_2d_bitmap_text(
    quads: &mut Vec<GpuOverlayVertex2d>,
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    scale: f32,
) {
    let font_size_px = crate::bitmap_font::legacy_scale_to_font_px(scale);
    push_2d_orlo_text(quads, text, pos_px, color, font_size_px);
}

fn push_2d_orlo_text(
    quads: &mut Vec<GpuOverlayVertex2d>,
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    font_size_px: f32,
) {
    crate::bitmap_font::rasterize_orlo_mono_runs(
        text,
        pos_px,
        font_size_px,
        |x0, y0, x1, y1, cov| {
            push_2d_rect_quad(
                quads,
                x0,
                y0,
                x1,
                y1,
                [color[0], color[1], color[2], color[3] * cov],
            );
        },
    );
}

fn push_2d_stroke_quad(
    quads: &mut Vec<GpuOverlayVertex2d>,
    a: [f32; 2],
    b: [f32; 2],
    width_px: f32,
    color: [f32; 4],
) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len < 1e-4 {
        return;
    }
    let half_w = (width_px * 0.5).max(0.5);
    let nx = -dy / len * half_w;
    let ny = dx / len * half_w;
    let v0 = GpuOverlayVertex2d {
        pos_px: [a[0] + nx, a[1] + ny],
        color,
        scalar_t: -1.0,
    };
    let v1 = GpuOverlayVertex2d {
        pos_px: [b[0] + nx, b[1] + ny],
        color,
        scalar_t: -1.0,
    };
    let v2 = GpuOverlayVertex2d {
        pos_px: [b[0] - nx, b[1] - ny],
        color,
        scalar_t: -1.0,
    };
    let v3 = GpuOverlayVertex2d {
        pos_px: [a[0] - nx, a[1] - ny],
        color,
        scalar_t: -1.0,
    };
    quads.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
}

fn push_2d_quad_outline(
    quads: &mut Vec<GpuOverlayVertex2d>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    width_px: f32,
    color: [f32; 4],
) {
    push_2d_stroke_quad(quads, [x0, y0], [x1, y0], width_px, color);
    push_2d_stroke_quad(quads, [x1, y0], [x1, y1], width_px, color);
    push_2d_stroke_quad(quads, [x1, y1], [x0, y1], width_px, color);
    push_2d_stroke_quad(quads, [x0, y1], [x0, y0], width_px, color);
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
    let mut guard = n.saturating_mul(n).saturating_add(4);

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

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_span(verts: &[GpuOverlayVertex2d]) -> (f32, f32) {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for v in verts {
            min_x = min_x.min(v.pos_px[0]);
            max_x = max_x.max(v.pos_px[0]);
            min_y = min_y.min(v.pos_px[1]);
            max_y = max_y.max(v.pos_px[1]);
        }
        (max_x - min_x, max_y - min_y)
    }

    #[test]
    fn hud_2d_scales_viewcube_and_triad_with_dpi_scale() {
        let mut viewcube_scene = CadScene::new();
        viewcube_scene.show_viewcube = true;
        viewcube_scene.show_triad = false;
        let (vc_1x, _) = build_overlay_2d_geometry_scaled(
            &viewcube_scene,
            None,
            1280,
            720,
            ThemeMode::Dark,
            1.0,
        );
        let (vc_2x, _) = build_overlay_2d_geometry_scaled(
            &viewcube_scene,
            None,
            1280,
            720,
            ThemeMode::Dark,
            2.0,
        );
        assert!(!vc_1x.is_empty());
        assert!(!vc_2x.is_empty());
        let (vc_w1, vc_h1) = quad_span(&vc_1x);
        let (vc_w2, vc_h2) = quad_span(&vc_2x);
        assert!(vc_w2 > vc_w1 * 1.8);
        assert!(vc_h2 > vc_h1 * 1.8);

        let mut triad_scene = CadScene::new();
        triad_scene.show_viewcube = false;
        triad_scene.show_triad = true;
        let (tr_1x, _) =
            build_overlay_2d_geometry_scaled(&triad_scene, None, 1280, 720, ThemeMode::Dark, 1.0);
        let (tr_2x, _) =
            build_overlay_2d_geometry_scaled(&triad_scene, None, 1280, 720, ThemeMode::Dark, 2.0);
        assert!(!tr_1x.is_empty());
        assert!(!tr_2x.is_empty());
        let (tr_w1, tr_h1) = quad_span(&tr_1x);
        let (tr_w2, tr_h2) = quad_span(&tr_2x);
        assert!(tr_w2 > tr_w1 * 1.8);
        assert!(tr_h2 > tr_h1 * 1.8);
    }
}
