//! GPU vertex record definitions, `wgpu` vertex buffer layouts, and CPU-side geometry
//! builders for analytical section caps and 2D/3D viewport overlays.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::offset_of;

use bytemuck::{Pod, Zeroable};
use cadr::brep::FaceId;
use calibr_model::BodyId;

use crate::camera::{
    OrbitCamera, ProjectionMode, dot3, normalize_or, orthonormal_basis, scale3, sub3,
};
use crate::overlay::{OverlayPrimitive, OverlayScene};
use crate::scene::{
    CadScene, FeaPlotMode, FeaPostConfig, HoverState, OverlayLine3d, ScalarColorbar, SceneBody,
    eval_fea_scalar_srgb,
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

/// Zero-copy per-frame overrides applied during GPU rendering without cloning [`CadScene`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveFrameOverrides<'a> {
    /// Optional camera override replacing `scene.camera` for this frame.
    pub camera: Option<&'a OrbitCamera>,
    /// Optional hover pre-selection state replacing `scene.hover` for this frame.
    pub hover: Option<HoverState>,
    /// Optional multi-face hover expansion set replacing `scene.selection.hovered_faces` for this frame.
    pub hovered_faces: Option<&'a BTreeSet<(BodyId, FaceId)>>,
    /// Optional preview/live-drag bodies overlaid on top of `scene.bodies` (replacing matching IDs).
    pub preview_bodies: Option<&'a BTreeMap<BodyId, SceneBody>>,
    /// Optional ViewCube hover highlight state replacing `scene.viewcube_hovered` for this frame.
    pub viewcube_hovered: Option<bool>,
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
    build_section_cap_geometry_with_preview(scene, None, rte_origin, theme)
}

#[must_use]
pub(crate) fn build_section_cap_geometry_with_preview(
    scene: &CadScene,
    preview_bodies: Option<&BTreeMap<BodyId, SceneBody>>,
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

    let mut bodies: Vec<&SceneBody> =
        Vec::with_capacity(scene.bodies.len() + preview_bodies.map_or(0, BTreeMap::len));
    for (bid, body) in &scene.bodies {
        if let Some(ov) = preview_bodies.and_then(|pb| pb.get(bid)) {
            bodies.push(ov);
        } else {
            bodies.push(body);
        }
    }
    if let Some(pb) = preview_bodies {
        for (bid, body) in pb {
            if !scene.bodies.contains_key(bid) {
                bodies.push(body);
            }
        }
    }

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

        for &body in &bodies {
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
        scale.clamp(0.5, 4.0)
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
    build_overlay_2d_geometry_scaled_with_camera(
        scene,
        &scene.camera,
        overlay,
        width,
        height,
        theme,
        dpi_scale,
    )
}

#[must_use]
pub(crate) fn build_overlay_2d_geometry_scaled_with_camera(
    scene: &CadScene,
    camera: &OrbitCamera,
    overlay: Option<&OverlayScene>,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) -> (Vec<GpuOverlayVertex2d>, Vec<GpuOverlayVertex2d>) {
    build_overlay_2d_geometry_scaled_with_overrides(
        scene,
        camera,
        scene.viewcube_hovered,
        overlay,
        width,
        height,
        theme,
        dpi_scale,
    )
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn build_overlay_2d_geometry_scaled_with_overrides(
    scene: &CadScene,
    camera: &OrbitCamera,
    viewcube_hovered: bool,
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
        let resolved_callouts =
            resolve_gpu_callout_positions(&ov.primitives, width as f32, height as f32, scale);
        let mut callout_idx = 0usize;
        for prim in &ov.primitives {
            match prim {
                OverlayPrimitive::Line {
                    start,
                    end,
                    color,
                    width,
                    dashed,
                } => {
                    push_2d_styled_segment(
                        &mut quads, &mut lines, *start, *end, *color, *width, *dashed, 0.0,
                    );
                }
                OverlayPrimitive::Polyline {
                    points,
                    closed,
                    color,
                    width,
                    dashed,
                } => {
                    let mut dash_offset_px = 0.0_f32;
                    for pair in points.windows(2) {
                        dash_offset_px += push_2d_styled_segment(
                            &mut quads,
                            &mut lines,
                            pair[0],
                            pair[1],
                            *color,
                            *width,
                            *dashed,
                            dash_offset_px,
                        );
                    }
                    if *closed
                        && points.len() >= 2
                        && let (Some(&first), Some(&last)) = (points.first(), points.last())
                    {
                        push_2d_styled_segment(
                            &mut quads,
                            &mut lines,
                            last,
                            first,
                            *color,
                            *width,
                            *dashed,
                            dash_offset_px,
                        );
                    }
                }
                OverlayPrimitive::Circle {
                    center,
                    radius,
                    color,
                    width,
                    filled,
                } => {
                    let segs = 24usize;
                    let r = radius.max(1.0);
                    if *filled {
                        for k in 0..segs {
                            let a0 = (k as f32) * std::f32::consts::TAU / (segs as f32);
                            let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                            let p0 = [center[0] + r * a0.cos(), center[1] + r * a0.sin()];
                            let p1 = [center[0] + r * a1.cos(), center[1] + r * a1.sin()];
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
                        }
                    } else if *width > 1.0 {
                        push_2d_ngon_disc_and_ring(
                            &mut quads, *center, r, segs, [0.0; 4], *width, *color,
                        );
                    } else {
                        for k in 0..segs {
                            let a0 = (k as f32) * std::f32::consts::TAU / (segs as f32);
                            let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                            let p0 = [center[0] + r * a0.cos(), center[1] + r * a0.sin()];
                            let p1 = [center[0] + r * a1.cos(), center[1] + r * a1.sin()];
                            push_2d_line(&mut lines, p0, p1, *color);
                        }
                    }
                }
                OverlayPrimitive::PolygonFill {
                    outer,
                    holes,
                    color,
                } => {
                    for tri in triangulate_polygon_with_holes_2d(outer, holes) {
                        for pos_px in tri {
                            quads.push(GpuOverlayVertex2d {
                                pos_px,
                                color: *color,
                                scalar_t: -1.0,
                            });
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
                    let pos = resolved_callouts
                        .get(callout_idx)
                        .copied()
                        .unwrap_or(*text_pos);
                    callout_idx += 1;
                    if !label.is_empty() {
                        let font_size_px = 13.0 * scale;
                        let (txt_w, txt_h) =
                            crate::bitmap_font::measure_orlo_mono(label, font_size_px);
                        let pad_x = (0.55 * font_size_px).max(6.0);
                        let pad_y = (0.32 * font_size_px).max(4.0);
                        let x0 = pos[0] - pad_x;
                        let y0 = pos[1] - pad_y;
                        let x1 = pos[0] + txt_w + pad_x;
                        let y1 = pos[1] + txt_h + pad_y;
                        let (pill_bg, pill_border, text_col) =
                            crate::theme::callout_pill_colors(theme, *color);
                        push_2d_rect_quad(&mut quads, x0, y0, x1, y1, pill_bg);
                        push_2d_quad_outline(&mut quads, x0, y0, x1, y1, 1.0 * scale, pill_border);
                        push_2d_orlo_text(&mut quads, label, pos, text_col, font_size_px);
                    }
                }
                OverlayPrimitive::TriadGizmo {
                    origin,
                    x_tip,
                    y_tip,
                    z_tip,
                } => {
                    let hub_r = 2.2 * scale;
                    let center_col = match theme {
                        ThemeMode::Dark => [0.85_f32, 0.88, 0.92, 0.95],
                        ThemeMode::Light => [0.20_f32, 0.25, 0.33, 0.95],
                    };
                    push_2d_ngon_disc_and_ring(
                        &mut quads, *origin, hub_r, 16, center_col, 0.0, [0.0; 4],
                    );
                    let font_px = crate::bitmap_font::legacy_scale_to_font_px(scale);
                    for (tip, col, lbl) in [
                        (*x_tip, [0.95_f32, 0.25, 0.25, 1.0], "X"),
                        (*y_tip, [0.22_f32, 0.85, 0.40, 1.0], "Y"),
                        (*z_tip, [0.25_f32, 0.58, 0.98, 1.0], "Z"),
                    ] {
                        push_2d_stroke_quad(&mut quads, *origin, tip, 2.0 * scale, col);
                        push_2d_orlo_text(
                            &mut quads,
                            lbl,
                            [tip[0] + 4.0 * scale, tip[1] - 4.0 * scale],
                            col,
                            font_px,
                        );
                    }
                }
                OverlayPrimitive::Badge {
                    pos,
                    color,
                    compact,
                    ..
                } => {
                    let r = (if *compact { 3.0_f32 } else { 4.2_f32 }) * scale;
                    push_2d_ngon_disc_and_ring(
                        &mut quads,
                        *pos,
                        r,
                        8,
                        [0.08_f32, 0.10, 0.14, 0.85],
                        1.4 * scale,
                        *color,
                    );
                }
            }
        }
    }

    // 2. Corner triad, ViewCube wireframe badge, and FEA Scalar Colorbar Legend with 5x7 text.
    append_scene_hud_2d(
        &mut quads,
        scene,
        camera,
        viewcube_hovered,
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
            scene.viewcube_hovered,
            width,
            height,
            scene.theme,
            1.0,
        );
    }

    (verts_3d, verts_2d)
}

#[allow(clippy::too_many_arguments)]
fn append_scene_hud_2d(
    quads: &mut Vec<GpuOverlayVertex2d>,
    scene: &CadScene,
    camera: &OrbitCamera,
    viewcube_hovered: bool,
    width: u32,
    height: u32,
    theme: ThemeMode,
    dpi_scale: f32,
) {
    if scene.show_triad {
        append_corner_triad_2d(quads, camera, width, height, theme, dpi_scale);
    }
    if scene.show_viewcube {
        append_viewcube_2d(
            quads,
            camera,
            viewcube_hovered,
            width,
            height,
            theme,
            dpi_scale,
        );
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
    let mut axes: [TriadAxis<'_>; 3] = [(0.0, 0.0, 0.0, 0.0, [0.0; 4], ""); 3];
    let mut axis_count = 0usize;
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
        axes[axis_count] = (depth, dx, dy, proj_len, col, lbl);
        axis_count += 1;
    }
    axes[..axis_count].sort_by(|a, b| a.0.total_cmp(&b.0));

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

    for &(_, dx, dy, proj_len, col, lbl) in &axes[..axis_count] {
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
    hovered: bool,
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
    if hovered {
        let palette = ThemePalette::for_mode(theme);
        let halo_r = 0.50 * size;
        let halo_fill = [palette.hover[0], palette.hover[1], palette.hover[2], 0.16];
        push_2d_ngon_disc_and_ring(
            quads,
            [cx, cy],
            halo_r,
            48,
            halo_fill,
            1.6 * dpi_scale,
            palette.hover,
        );
    }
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
    let vc_x0 = logical_w - margin - size;
    let vc_x1 = logical_w - margin;
    let vc_y0 = margin;
    let vc_y1 = margin + size;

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
            let f_min_x = q.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let f_max_x = q.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let f_min_y = q.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let f_max_y = q.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);

            let font_px = 14.0_f32 * dpi_scale;
            let (glyph_w, line_h) = crate::bitmap_font::measure_orlo_mono(lbl, font_px);
            let glyph_h = (font_px * 0.72).max(7.0 * dpi_scale);
            let face_margin = 1.5_f32 * dpi_scale;
            let pad = 1.0_f32 * dpi_scale;
            let min_gx = f_min_x + face_margin;
            let max_gx = f_max_x - glyph_w - face_margin;
            let min_gy = f_min_y + face_margin;
            let max_gy = f_max_y - glyph_h - face_margin;
            if min_gx <= max_gx && min_gy <= max_gy {
                let gx = (q_cx - 0.5 * glyph_w)
                    .clamp(min_gx, max_gx)
                    .clamp(vc_x0 + pad, vc_x1 - glyph_w - pad);
                let gy = (q_cy - 0.5 * glyph_h)
                    .clamp(min_gy, max_gy)
                    .clamp(vc_y0 + pad, vc_y1 - glyph_h - pad);
                let quad_f64 = q.map(|p| [f64::from(p[0]), f64::from(p[1])]);
                let padded_corners = [
                    [f64::from(gx - pad), f64::from(gy - pad)],
                    [f64::from(gx + glyph_w + pad), f64::from(gy - pad)],
                    [f64::from(gx + glyph_w + pad), f64::from(gy + glyph_h + pad)],
                    [f64::from(gx - pad), f64::from(gy + glyph_h + pad)],
                ];
                if padded_corners
                    .iter()
                    .all(|&pt| point_in_ring_2d(pt, &quad_f64))
                {
                    let draw_y = gy - (line_h - glyph_h) * 0.35;
                    push_2d_orlo_text(quads, lbl, [gx.round(), draw_y.round()], text_col, font_px);
                }
            }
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
        let (sf_lbl, fill_col, border_col, text_col) =
            crate::scene::scalar_colorbar_sf_badge(sf, fea_post.fos_threshold);
        push_2d_rect_quad(
            quads,
            x0 + 8.0 * dpi_scale,
            badge_y0,
            x1 - 8.0 * dpi_scale,
            badge_y1,
            fill_col,
        );
        push_2d_quad_outline(
            quads,
            x0 + 8.0 * dpi_scale,
            badge_y0,
            x1 - 8.0 * dpi_scale,
            badge_y1,
            1.0 * dpi_scale,
            border_col,
        );
        push_2d_orlo_text(
            quads,
            &sf_lbl,
            [x0 + 16.0 * dpi_scale, badge_y0 + 5.0 * dpi_scale],
            text_col,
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

#[allow(clippy::too_many_arguments)]
fn push_2d_styled_segment(
    quads: &mut Vec<GpuOverlayVertex2d>,
    lines: &mut Vec<GpuOverlayVertex2d>,
    a: [f32; 2],
    b: [f32; 2],
    color: [f32; 4],
    width: f32,
    dashed: bool,
    dash_offset_px: f32,
) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-4 {
        return 0.0;
    }
    let stroke_w = if width.is_finite() && width > 0.0 {
        width
    } else {
        1.0
    };
    if !dashed && stroke_w <= 1.0 {
        push_2d_line(lines, a, b, color);
        return len;
    }
    if !dashed || len > 32_768.0 {
        push_2d_stroke_quad(quads, a, b, stroke_w, color);
        return len;
    }
    const DASH_ON_PX: f32 = 4.0;
    const DASH_PERIOD_PX: f32 = 8.0;
    let ux = dx / len;
    let uy = dy / len;
    let phase = dash_offset_px.rem_euclid(DASH_PERIOD_PX);
    let mut cycle_start = -phase;
    while cycle_start < len {
        let on_start = cycle_start.max(0.0);
        let on_end = (cycle_start + DASH_ON_PX).min(len);
        if on_end - on_start > 1e-3 {
            let p0 = [a[0] + ux * on_start, a[1] + uy * on_start];
            let p1 = [a[0] + ux * on_end, a[1] + uy * on_end];
            push_2d_stroke_quad(quads, p0, p1, stroke_w, color);
        }
        cycle_start += DASH_PERIOD_PX;
    }
    len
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

fn push_2d_ngon_disc_and_ring(
    quads: &mut Vec<GpuOverlayVertex2d>,
    center: [f32; 2],
    radius: f32,
    segments: usize,
    fill_color: [f32; 4],
    ring_width: f32,
    ring_color: [f32; 4],
) {
    if segments < 3 || !radius.is_finite() || radius <= 0.0 {
        return;
    }
    let r_in = (radius - 0.5 * ring_width).max(0.0);
    let r_out = radius + 0.5 * ring_width;
    let step = std::f32::consts::TAU / (segments as f32);
    let (mut s0, mut c0) = (0.0_f32, 1.0_f32);
    for k in 0..segments {
        let a1 = ((k + 1) as f32) * step;
        let (s1, c1) = a1.sin_cos();

        if fill_color[3] > 0.0 {
            let p0 = [center[0] + radius * c0, center[1] + radius * s0];
            let p1 = [center[0] + radius * c1, center[1] + radius * s1];
            quads.extend_from_slice(&[
                GpuOverlayVertex2d {
                    pos_px: center,
                    color: fill_color,
                    scalar_t: -1.0,
                },
                GpuOverlayVertex2d {
                    pos_px: p0,
                    color: fill_color,
                    scalar_t: -1.0,
                },
                GpuOverlayVertex2d {
                    pos_px: p1,
                    color: fill_color,
                    scalar_t: -1.0,
                },
            ]);
        }

        if ring_width > 0.0 && ring_color[3] > 0.0 {
            let v_in0 = GpuOverlayVertex2d {
                pos_px: [center[0] + r_in * c0, center[1] + r_in * s0],
                color: ring_color,
                scalar_t: -1.0,
            };
            let v_out0 = GpuOverlayVertex2d {
                pos_px: [center[0] + r_out * c0, center[1] + r_out * s0],
                color: ring_color,
                scalar_t: -1.0,
            };
            let v_out1 = GpuOverlayVertex2d {
                pos_px: [center[0] + r_out * c1, center[1] + r_out * s1],
                color: ring_color,
                scalar_t: -1.0,
            };
            let v_in1 = GpuOverlayVertex2d {
                pos_px: [center[0] + r_in * c1, center[1] + r_in * s1],
                color: ring_color,
                scalar_t: -1.0,
            };
            quads.extend_from_slice(&[v_in0, v_out0, v_out1, v_in0, v_out1, v_in1]);
        }
        s0 = s1;
        c0 = c1;
    }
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

fn resolve_gpu_callout_positions(
    primitives: &[OverlayPrimitive],
    vp_w: f32,
    vp_h: f32,
    dpi_scale: f32,
) -> Vec<[f32; 2]> {
    let hud_scale = dpi_scale.clamp(0.5, 4.0);
    let font_size_px = 13.0 * hud_scale;
    let pad_x = (0.55 * font_size_px).max(6.0);
    let pad_y = (0.32 * font_size_px).max(4.0);
    let margin_x = 12.0 * hud_scale;
    let margin_top = 56.0 * hud_scale;
    let margin_bottom = 14.0 * hud_scale;
    let gap_x = 2.0 * hud_scale;
    let gap_y = 4.0 * hud_scale;

    struct Item {
        idx: usize,
        x0: f32,
        y0: f32,
        w: f32,
        h: f32,
        min_y: f32,
        max_y: f32,
    }

    let mut out = Vec::new();
    let mut items = Vec::new();
    for prim in primitives {
        if let OverlayPrimitive::DimensionCallout {
            text_pos, label, ..
        } = prim
        {
            let idx = out.len();
            out.push(*text_pos);
            if label.is_empty() || vp_w <= 0.0 || vp_h <= 0.0 {
                continue;
            }
            let (txt_w, txt_h) = crate::bitmap_font::measure_orlo_mono(label, font_size_px);
            let pill_w = txt_w + 2.0 * pad_x;
            let pill_h = txt_h + 2.0 * pad_y;
            let max_x = vp_w - pill_w - margin_x;
            let x0 = if max_x >= margin_x {
                (text_pos[0] - pad_x).clamp(margin_x, max_x)
            } else {
                (text_pos[0] - pad_x).clamp(0.0, (vp_w - pill_w).max(0.0))
            };
            let max_y_raw = vp_h - pill_h - margin_bottom;
            let (min_y, max_y) = if max_y_raw >= margin_top {
                (margin_top, max_y_raw)
            } else {
                (0.0, (vp_h - pill_h).max(0.0))
            };
            let y0 = (text_pos[1] - pad_y).clamp(min_y, max_y);
            items.push(Item {
                idx,
                x0,
                y0,
                w: pill_w,
                h: pill_h,
                min_y,
                max_y,
            });
        }
    }

    if items.is_empty() {
        return out;
    }

    items.sort_by(|a, b| a.y0.total_cmp(&b.y0).then_with(|| a.x0.total_cmp(&b.x0)));
    let mut placed: Vec<[f32; 4]> = Vec::with_capacity(items.len());
    for item in items {
        let mut y0 = item.y0;
        let orig_y0 = y0;
        let x0 = item.x0;
        let x1 = x0 + item.w;

        let mut pushed_down = false;
        for _ in 0..=placed.len() {
            let y1 = y0 + item.h;
            let mut max_overlap_y1: Option<f32> = None;
            for p in &placed {
                let h_ov = x0 < p[2] + gap_x && x1 + gap_x > p[0];
                let v_ov = y0 < p[3] + gap_y && y1 + gap_y > p[1];
                if h_ov && v_ov {
                    max_overlap_y1 = Some(max_overlap_y1.map_or(p[3], |cur| cur.max(p[3])));
                }
            }
            if let Some(oy1) = max_overlap_y1 {
                y0 = oy1 + gap_y;
                pushed_down = true;
            } else {
                break;
            }
        }

        if pushed_down && y0 > item.max_y {
            let mut up_y0 = orig_y0;
            for _ in 0..=placed.len() {
                let up_y1 = up_y0 + item.h;
                let mut min_overlap_y0: Option<f32> = None;
                for p in &placed {
                    let h_ov = x0 < p[2] + gap_x && x1 + gap_x > p[0];
                    let v_ov = up_y0 < p[3] + gap_y && up_y1 + gap_y > p[1];
                    if h_ov && v_ov {
                        min_overlap_y0 = Some(min_overlap_y0.map_or(p[1], |cur| cur.min(p[1])));
                    }
                }
                if let Some(oy0) = min_overlap_y0 {
                    up_y0 = oy0 - item.h - gap_y;
                } else {
                    break;
                }
            }
            if up_y0 >= item.min_y {
                y0 = up_y0;
            } else {
                y0 = y0.clamp(item.min_y, item.max_y);
            }
        } else {
            y0 = y0.clamp(item.min_y, item.max_y);
        }

        placed.push([x0, y0, x1, y0 + item.h]);
        out[item.idx] = [x0 + pad_x, y0 + pad_y];
    }

    out
}

fn signed_area2_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut area2 = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    area2
}

fn clean_ring_2d(ring: &[[f32; 2]]) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for p in ring {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let q = [f64::from(p[0]), f64::from(p[1])];
        if pts
            .last()
            .is_some_and(|prev| (prev[0] - q[0]).abs() <= 1e-9 && (prev[1] - q[1]).abs() <= 1e-9)
        {
            continue;
        }
        pts.push(q);
    }
    while pts.len() >= 2
        && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && (first[0] - last[0]).abs() <= 1e-9
        && (first[1] - last[1]).abs() <= 1e-9
    {
        pts.pop();
    }
    pts
}

fn point_in_ring_2d(pt: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if (a[1] > pt[1]) != (b[1] > pt[1]) {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn is_in_ccw_cone(
    prev: [f64; 2],
    curr: [f64; 2],
    next: [f64; 2],
    target: [f64; 2],
    strict: bool,
) -> bool {
    let e_in = [prev[0] - curr[0], prev[1] - curr[1]];
    let e_out = [next[0] - curr[0], next[1] - curr[1]];
    let d = [target[0] - curr[0], target[1] - curr[1]];
    let c_corner = e_out[0] * e_in[1] - e_out[1] * e_in[0];
    let c_out = e_out[0] * d[1] - e_out[1] * d[0];
    let c_in = d[0] * e_in[1] - d[1] * e_in[0];
    if strict {
        if c_corner >= -1e-12 {
            c_out > 1e-12 && c_in > 1e-12
        } else {
            c_out > 1e-12 || c_in > 1e-12
        }
    } else if c_corner >= -1e-12 {
        c_out >= -1e-12 && c_in >= -1e-12
    } else {
        c_out >= -1e-12 || c_in >= -1e-12
    }
}

fn resolve_cone_vertex(poly: &[[f64; 2]], candidate: usize, m: [f64; 2]) -> usize {
    let n = poly.len();
    let pt = poly[candidate];
    let prev = poly[(candidate + n - 1) % n];
    let next = poly[(candidate + 1) % n];
    for strict in [true, false] {
        if is_in_ccw_cone(prev, pt, next, m, strict) {
            return candidate;
        }
        for (idx, &v) in poly.iter().enumerate() {
            if idx != candidate && (v[0] - pt[0]).abs() <= 1e-12 && (v[1] - pt[1]).abs() <= 1e-12 {
                let p = poly[(idx + n - 1) % n];
                let nx = poly[(idx + 1) % n];
                if is_in_ccw_cone(p, v, nx, m, strict) {
                    return idx;
                }
            }
        }
    }
    candidate
}

fn find_hole_bridge_vertex(poly: &[[f64; 2]], m: [f64; 2]) -> Option<usize> {
    let n = poly.len();
    if n < 3 {
        return None;
    }

    // Cast +X horizontal ray from M to find the closest intersection I on an edge of `poly`.
    let mut best_ix = f64::INFINITY;
    let mut best_edge: Option<(usize, usize)> = None;
    let mut exact_vertex: Option<usize> = None;

    for i in 0..n {
        let j = (i + 1) % n;
        let a = poly[i];
        let b = poly[j];
        let ay_eq = (a[1] - m[1]).abs() <= 1e-12;
        let by_eq = (b[1] - m[1]).abs() <= 1e-12;

        if ay_eq && by_eq {
            if a[0].max(b[0]) >= m[0] - 1e-12 {
                let (v_idx, vx) = if a[0] >= m[0] - 1e-12 && b[0] >= m[0] - 1e-12 {
                    if a[0] <= b[0] { (i, a[0]) } else { (j, b[0]) }
                } else if a[0] >= m[0] - 1e-12 {
                    (i, a[0])
                } else {
                    (j, b[0])
                };
                if vx < best_ix - 1e-12 {
                    best_ix = vx;
                    best_edge = Some((i, j));
                    exact_vertex = Some(v_idx);
                }
            }
            continue;
        }

        if (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]) {
            let t = (m[1] - a[1]) / (b[1] - a[1]);
            let ix = a[0] + t * (b[0] - a[0]);
            if ix >= m[0] - 1e-12 && ix < best_ix - 1e-12 {
                best_ix = ix;
                best_edge = Some((i, j));
                if (ix - a[0]).abs() <= 1e-12 && ay_eq {
                    exact_vertex = Some(i);
                } else if (ix - b[0]).abs() <= 1e-12 && by_eq {
                    exact_vertex = Some(j);
                } else {
                    exact_vertex = None;
                }
            }
        }
    }

    let (ei, ej) = best_edge?;
    if let Some(v_idx) = exact_vertex {
        return Some(resolve_cone_vertex(poly, v_idx, m));
    }

    let p_idx = if poly[ei][0] >= poly[ej][0] { ei } else { ej };
    let p_pt = poly[p_idx];
    let i_pt = [best_ix, m[1]];

    // Check if any vertex of `poly` lies inside triangle (M, I, P); if so, select the one
    // with minimum angle from the +X ray (breaking ties by distance to M).
    let mut best_v = p_idx;
    let mut best_slope = f64::INFINITY;
    let mut best_dist_sq = f64::INFINITY;

    for (idx, &v) in poly.iter().enumerate() {
        if idx == p_idx {
            continue;
        }
        if (v[0] - m[0]).abs() <= 1e-12 && (v[1] - m[1]).abs() <= 1e-12 {
            continue;
        }
        if (v[0] - p_pt[0]).abs() <= 1e-12 && (v[1] - p_pt[1]).abs() <= 1e-12 {
            continue;
        }
        if point_in_tri_2d(v, m, i_pt, p_pt) {
            let dx = (v[0] - m[0]).max(0.0);
            let dy = (v[1] - m[1]).abs();
            let slope = if dx > 1e-12 { dy / dx } else { f64::INFINITY };
            let dist_sq = dx * dx + dy * dy;
            if slope < best_slope - 1e-12
                || ((slope - best_slope).abs() <= 1e-12 && dist_sq < best_dist_sq)
            {
                best_slope = slope;
                best_dist_sq = dist_sq;
                best_v = idx;
            }
        }
    }

    Some(resolve_cone_vertex(poly, best_v, m))
}

/// Triangulates a 2D polygon with optional cutout holes via Eberly hole bridging and ear clipping.
///
/// Each hole's rightmost vertex is connected to a mutually visible outer-ring vertex via a
/// zero-width bridge edge (in descending rightmost-`x` order) before ear-clipping the resulting
/// simple polygon. Degenerate polygons fall back safely to triangle fan emission.
fn triangulate_polygon_with_holes_2d(
    outer: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
) -> Vec<[[f32; 2]; 3]> {
    let mut poly = clean_ring_2d(outer);
    if poly.len() < 3 {
        return Vec::new();
    }
    let outer_area2 = signed_area2_2d(&poly);
    if outer_area2.abs() <= 1e-12 {
        return Vec::new();
    }
    if outer_area2 < 0.0 {
        poly.reverse();
    }

    // Normalize valid holes to CW winding (opposite of CCW outer) and sort by rightmost X descending.
    let mut prepared_holes: Vec<(f64, usize, Vec<[f64; 2]>)> = Vec::new();
    for raw_hole in holes {
        let mut h = clean_ring_2d(raw_hole);
        if h.len() < 3 {
            continue;
        }
        let h_area2 = signed_area2_2d(&h);
        if h_area2.abs() <= 1e-12 {
            continue;
        }
        if h_area2 > 0.0 {
            h.reverse();
        }
        let mut m_idx = 0usize;
        for (i, p) in h.iter().enumerate().skip(1) {
            if p[0] > h[m_idx][0] || ((p[0] - h[m_idx][0]).abs() <= 1e-12 && p[1] > h[m_idx][1]) {
                m_idx = i;
            }
        }
        prepared_holes.push((h[m_idx][0], m_idx, h));
    }

    prepared_holes.sort_by(|a, b| b.0.total_cmp(&a.0));

    for (_, m_idx, hole) in prepared_holes {
        let m = hole[m_idx];
        let in_poly = point_in_ring_2d(m, &poly) || {
            let inv = 1.0 / (hole.len() as f64);
            let centroid = hole.iter().fold([0.0_f64, 0.0_f64], |acc, p| {
                [acc[0] + p[0] * inv, acc[1] + p[1] * inv]
            });
            point_in_ring_2d(centroid, &poly)
        };
        if !in_poly {
            continue;
        }
        let Some(bridge_idx) = find_hole_bridge_vertex(&poly, m) else {
            continue;
        };
        let mut merged = Vec::with_capacity(poly.len() + hole.len() + 2);
        merged.extend_from_slice(&poly[..=bridge_idx]);
        merged.extend_from_slice(&hole[m_idx..]);
        merged.extend_from_slice(&hole[..=m_idx]);
        merged.extend_from_slice(&poly[bridge_idx..]);
        poly = merged;
    }

    ear_clip_polygon_2d(&poly)
        .into_iter()
        .map(|[i0, i1, i2]| {
            [
                [poly[i0][0] as f32, poly[i0][1] as f32],
                [poly[i1][0] as f32, poly[i1][1] as f32],
                [poly[i2][0] as f32, poly[i2][1] as f32],
            ]
        })
        .collect()
}

fn ear_clip_polygon_2d(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    // Compute signed area to determine winding order.
    let area2 = signed_area2_2d(pts);
    let ccw = area2 >= 0.0;

    let mut rem: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n.saturating_mul(n).saturating_add(4);

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for pass in 0..2 {
            let allow_collinear = pass == 1;
            for i in 0..m {
                let i_prev = rem[(i + m - 1) % m];
                let i_curr = rem[i];
                let i_next = rem[(i + 1) % m];
                let a = pts[i_prev];
                let b = pts[i_curr];
                let c = pts[i_next];

                let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                let is_convex = if allow_collinear {
                    if ccw { cross >= -1e-12 } else { cross <= 1e-12 }
                } else if ccw {
                    cross > 1e-12
                } else {
                    cross < -1e-12
                };
                if !is_convex {
                    continue;
                }

                let mut has_inside = false;
                if cross.abs() > 1e-12 {
                    for &idx in &rem {
                        if idx == i_prev || idx == i_curr || idx == i_next {
                            continue;
                        }
                        let p = pts[idx];
                        // Bridge-merged polygons duplicate vertices at different indices; skip
                        // duplicates that coincide with the candidate ear's own corners.
                        if ((p[0] - a[0]).abs() <= 1e-12 && (p[1] - a[1]).abs() <= 1e-12)
                            || ((p[0] - b[0]).abs() <= 1e-12 && (p[1] - b[1]).abs() <= 1e-12)
                            || ((p[0] - c[0]).abs() <= 1e-12 && (p[1] - c[1]).abs() <= 1e-12)
                        {
                            continue;
                        }
                        if point_in_tri_2d(p, a, b, c) {
                            has_inside = true;
                            break;
                        }
                    }
                }
                if !has_inside {
                    if cross.abs() > 1e-12 {
                        tris.push([i_prev, i_curr, i_next]);
                    }
                    rem.remove(i);
                    clipped = true;
                    break;
                }
            }
            if clipped {
                break;
            }
        }
        if !clipped {
            break;
        }
    }

    if rem.len() == 3 {
        let a = pts[rem[0]];
        let b = pts[rem[1]];
        let c = pts[rem[2]];
        let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if cross.abs() > 1e-12 {
            tris.push([rem[0], rem[1], rem[2]]);
        }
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

    #[test]
    fn polygon_fill_hole_triangulation_cuts_out_interior_and_preserves_area() {
        let mut scene = CadScene::new();
        scene.show_viewcube = false;
        scene.show_triad = false;

        let outer = vec![[40.0, 40.0], [200.0, 40.0], [200.0, 140.0], [40.0, 140.0]];
        let hole_a = vec![[70.0, 65.0], [70.0, 115.0], [110.0, 115.0], [110.0, 65.0]];
        let hole_b = vec![[135.0, 70.0], [175.0, 70.0], [175.0, 110.0], [135.0, 110.0]];
        let mut ov = OverlayScene::new();
        ov.push(OverlayPrimitive::PolygonFill {
            outer,
            holes: vec![hole_a, hole_b],
            color: [0.1, 0.7, 0.9, 0.35],
        });

        let (quads, _) =
            build_overlay_2d_geometry_scaled(&scene, Some(&ov), 320, 240, ThemeMode::Dark, 1.0);
        assert_eq!(quads.len() % 3, 0);
        assert!(quads.len() >= 18);

        let mut total_area = 0.0_f64;
        for tri in quads.as_chunks::<3>().0 {
            let a = [f64::from(tri[0].pos_px[0]), f64::from(tri[0].pos_px[1])];
            let b = [f64::from(tri[1].pos_px[0]), f64::from(tri[1].pos_px[1])];
            let c = [f64::from(tri[2].pos_px[0]), f64::from(tri[2].pos_px[1])];
            let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
            total_area += area;
            assert!(
                !point_in_tri_2d([90.0, 90.0], a, b, c),
                "hole_a center must not be covered by any triangle"
            );
            assert!(
                !point_in_tri_2d([155.0, 90.0], a, b, c),
                "hole_b center must not be covered by any triangle"
            );
        }

        // Expected area = 160*100 - 40*50 - 40*40 = 16000 - 2000 - 1600 = 12400.
        assert!(
            (total_area - 12_400.0).abs() < 1e-3,
            "expected net area 12400.0, got {total_area}"
        );
    }

    #[test]
    fn gpu_viewcube_halo_triad_and_badge_match_cpu_primitives() {
        let mut scene = CadScene::new();
        scene.show_triad = false;
        scene.show_viewcube = true;
        scene.viewcube_hovered = false;
        let (vc_base, _) =
            build_overlay_2d_geometry_scaled(&scene, None, 640, 480, ThemeMode::Dark, 1.0);

        scene.viewcube_hovered = true;
        let (vc_hovered, _) =
            build_overlay_2d_geometry_scaled(&scene, None, 640, 480, ThemeMode::Dark, 1.0);
        // 48 segments * (1 disc tri + 2 ring tris) * 3 verts = 432 additional vertices.
        assert_eq!(vc_hovered.len(), vc_base.len() + 432);
        let palette = ThemePalette::for_mode(ThemeMode::Dark);
        assert!(vc_hovered.iter().any(|v| {
            (v.color[0] - palette.hover[0]).abs() < 1e-6 && (v.color[3] - 0.16).abs() < 1e-6
        }));
        assert!(
            vc_hovered
                .iter()
                .any(|v| v.color == palette.hover && v.pos_px[0] > 500.0)
        );

        // TriadGizmo emits quad strokes + center hub + Orlo text quads (no line list vertices).
        scene.show_viewcube = false;
        let mut triad_ov = OverlayScene::new();
        triad_ov.push(OverlayPrimitive::TriadGizmo {
            origin: [100.0, 100.0],
            x_tip: [130.0, 100.0],
            y_tip: [100.0, 70.0],
            z_tip: [120.0, 120.0],
        });
        let (triad_quads, triad_lines) = build_overlay_2d_geometry_scaled(
            &scene,
            Some(&triad_ov),
            640,
            480,
            ThemeMode::Dark,
            1.0,
        );
        assert!(triad_lines.is_empty());
        assert!(triad_quads.len() > 30);
        assert_eq!(triad_quads.len() % 3, 0);

        // Badge emits octagon disc + colored ring respecting compact vs full radii.
        let mut compact_ov = OverlayScene::new();
        compact_ov.push(OverlayPrimitive::Badge {
            pos: [200.0, 200.0],
            kind: crate::overlay::BadgeKind::Horizontal,
            color: [0.3, 0.8, 0.9, 1.0],
            compact: true,
        });
        let (compact_quads, _) = build_overlay_2d_geometry_scaled(
            &scene,
            Some(&compact_ov),
            640,
            480,
            ThemeMode::Dark,
            1.0,
        );

        let mut full_ov = OverlayScene::new();
        full_ov.push(OverlayPrimitive::Badge {
            pos: [200.0, 200.0],
            kind: crate::overlay::BadgeKind::Horizontal,
            color: [0.3, 0.8, 0.9, 1.0],
            compact: false,
        });
        let (full_quads, _) = build_overlay_2d_geometry_scaled(
            &scene,
            Some(&full_ov),
            640,
            480,
            ThemeMode::Dark,
            1.0,
        );

        // 8 segments * (1 disc tri + 2 ring tris) * 3 verts = 72 vertices each.
        assert_eq!(compact_quads.len(), 72);
        assert_eq!(full_quads.len(), 72);
        let (cw, ch) = quad_span(&compact_quads);
        let (fw, fh) = quad_span(&full_quads);
        assert!(fw > cw + 2.0 && fh > ch + 2.0);
    }

    #[test]
    fn corner_triad_gpu_vectors_match_camera_world_axis_projections() {
        use crate::StandardView;

        let width = 640_u32;
        let height = 480_u32;
        let origin = [46.0_f32, (height as f32) - 46.0_f32];
        let eps = 0.05_f64;

        let mut cameras = Vec::new();
        for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
            for view in [
                StandardView::Front,
                StandardView::Back,
                StandardView::Left,
                StandardView::Right,
                StandardView::Top,
                StandardView::Bottom,
                StandardView::Isometric,
                StandardView::Trimetric,
            ] {
                let mut cam = OrbitCamera {
                    projection: proj,
                    ..OrbitCamera::default()
                };
                cam.snap_view(view, Some(([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])));
                cameras.push((format!("{proj:?}/{view:?}"), cam));
            }
        }
        // Demo 2 cameras looking toward root and tip of cantilever beam.
        for (label, eye, target) in [
            ("demo2_step06", [-45.0, -80.0, 60.0], [50.0, 5.0, 5.0]),
            ("demo2_step12", [-55.0, -80.0, 50.0], [45.0, 5.0, 5.0]),
            ("demo2_step13", [120.0, -95.0, 58.0], [35.0, 5.0, 5.0]),
        ] {
            let cam = OrbitCamera {
                eye,
                target,
                up: [0.0, 0.0, 1.0],
                ..OrbitCamera::default()
            };
            cameras.push((label.to_owned(), cam));
        }

        let axes = [
            ([1.0_f64, 0.0, 0.0], [0.95_f32, 0.28, 0.28, 1.0], "X"),
            ([0.0_f64, 1.0, 0.0], [0.24_f32, 0.85, 0.42, 1.0], "Y"),
            ([0.0_f64, 0.0, 1.0], [0.28_f32, 0.60, 0.98, 1.0], "Z"),
        ];

        for (label, cam) in &cameras {
            let mut scene = CadScene::new();
            scene.camera = *cam;
            scene.theme = ThemeMode::Dark;
            scene.show_grid = false;
            scene.show_viewcube = false;
            scene.show_triad = true;
            let (quads, _) =
                build_overlay_2d_geometry_scaled(&scene, None, width, height, ThemeMode::Dark, 1.0);

            let p_target = cam
                .project_point(cam.target, width, height)
                .unwrap_or([0.0; 3]);
            for (axis_vec, axis_col, axis_lbl) in axes {
                let p_tip = cam
                    .project_point(
                        [
                            cam.target[0] + axis_vec[0] * eps,
                            cam.target[1] + axis_vec[1] * eps,
                            cam.target[2] + axis_vec[2] * eps,
                        ],
                        width,
                        height,
                    )
                    .unwrap_or(p_target);
                let px_dx = p_tip[0] - p_target[0];
                let px_dy = p_tip[1] - p_target[1];
                let px_len = px_dx.hypot(px_dy);

                let stroke_dir = quads.as_chunks::<6>().0.iter().find_map(|tri_pair| {
                    if tri_pair[0].color != axis_col {
                        return None;
                    }
                    let a_mid = [
                        0.5 * (tri_pair[0].pos_px[0] + tri_pair[5].pos_px[0]),
                        0.5 * (tri_pair[0].pos_px[1] + tri_pair[5].pos_px[1]),
                    ];
                    if (a_mid[0] - origin[0]).hypot(a_mid[1] - origin[1]) > 1e-3 {
                        return None;
                    }
                    let b_mid = [
                        0.5 * (tri_pair[1].pos_px[0] + tri_pair[2].pos_px[0]),
                        0.5 * (tri_pair[1].pos_px[1] + tri_pair[2].pos_px[1]),
                    ];
                    let dx = b_mid[0] - a_mid[0];
                    let dy = b_mid[1] - a_mid[1];
                    let len = dx.hypot(dy);
                    (len > 1e-3).then_some([dx / len, dy / len, len])
                });

                if px_len > 0.25 {
                    assert!(
                        stroke_dir.is_some(),
                        "{label} axis {axis_lbl} expected visible triad arm"
                    );
                    if let Some([tdx, tdy, tlen]) = stroke_dir
                        && (axis_lbl != "Z"
                            || cam.projection != ProjectionMode::Orthographic
                            || tlen >= 4.0)
                    {
                        let ux = px_dx / px_len;
                        let uy = px_dy / px_len;
                        let align = tdx * ux + tdy * uy;
                        assert!(
                            align > 0.995,
                            "{label} axis {axis_lbl} triad dir [{tdx:.3}, {tdy:.3}] disagrees with camera project_point dir [{ux:.3}, {uy:.3}] (dot={align:.4})"
                        );
                    }
                }
            }
        }
    }
}
