//! Ground grid, body edges, 2D/3D overlays, viewcube, triad, and colorbar drawing.

use std::collections::BTreeSet;

use cadr::brep::EdgeId;

use crate::bitmap_font::{legacy_scale_to_font_px, measure_orlo_mono, rasterize_orlo_mono_pixels};
use crate::camera::{
    OrbitCamera, ProjectionMode, StandardView, add3, dot3, mul_mat4_vec4, norm3, normalize_or,
    scale3, sub3,
};
use crate::overlay::{BadgeKind, OverlayPrimitive, OverlayScene};
use crate::pbr::ground_plane_shadow_attenuation;
use crate::scene::{
    CadScene, FeaPlotMode, FeaPostConfig, ScalarColorbar, SceneBody, ShadingMode, colormap_fos,
    fea_colormap_srgb,
};
use crate::section::SectionPlane;
use crate::theme::{ThemeMode, ThemePalette, srgb_to_linear};

use super::framebuffer::{
    AaLineArgs, DepthTestMode, EdgeDrawOpts, FrameBuffer, LinearAaLineArgs, LinearEdgeDrawOpts,
    clamp_inclusive_pixel_bounds,
};
use super::mesh::smoothstep_f32;

struct GroundGridParams {
    target_x: f64,
    target_y: f64,
    fade_radius_sq: f64,
    inv_fade_radius: f64,
    max_t_sq: f64,
    minor_step: f64,
    major_step: f64,
    inv_minor_step: f64,
    inv_major_step: f64,
    cast_shadow: bool,
    show_grid: bool,
    key_dir: [f64; 3],
    scene_bounds: Option<([f64; 3], [f64; 3])>,
    minor_lin: [f32; 3],
    major_lin: [f32; 3],
    minor_alpha: f32,
    major_alpha: f32,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn shade_ground_grid_pixel(
    px: usize,
    py: usize,
    hit_x: f64,
    hit_y: f64,
    r_dist_sq: f64,
    t: f64,
    horizon_fade: f32,
    params: &GroundGridParams,
    fb: &mut FrameBuffer,
) {
    if params.cast_shadow {
        let att = ground_plane_shadow_attenuation(
            [hit_x, hit_y, 0.0],
            0.0,
            params.key_dir,
            params.scene_bounds,
        );
        if att < 0.999 {
            fb.blend_pixel(px, py, [0.0, 0.0, 0.0], (1.0 - att) * 0.55);
        }
    }
    if !params.show_grid || horizon_fade <= 0.0 {
        return;
    }

    let r_dist = r_dist_sq.sqrt();
    let norm_d = ((r_dist * params.inv_fade_radius).clamp(0.0, 1.0)) as f32;
    let exp_fade = (-2.8_f32 * norm_d * norm_d).exp() * (1.0 - smoothstep_f32(0.72, 1.0, norm_d));
    let dist_fade = exp_fade * horizon_fade;
    let line_tol = (t * 0.0022).max(params.minor_step * 0.012);

    let dx_major = (hit_x * params.inv_major_step).fract().abs();
    let dy_major = (hit_y * params.inv_major_step).fract().abs();
    let d_major = dx_major
        .min(1.0 - dx_major)
        .min(dy_major.min(1.0 - dy_major))
        * params.major_step;
    let major_tol = line_tol * 1.4;

    if d_major <= major_tol {
        let cov = (1.0 - d_major / major_tol).clamp(0.0, 1.0) as f32;
        fb.blend_pixel(
            px,
            py,
            params.major_lin,
            params.major_alpha * cov * dist_fade,
        );
        return;
    }

    let dx_minor = (hit_x * params.inv_minor_step).fract().abs();
    let dy_minor = (hit_y * params.inv_minor_step).fract().abs();
    let d_minor = dx_minor
        .min(1.0 - dx_minor)
        .min(dy_minor.min(1.0 - dy_minor))
        * params.minor_step;
    if d_minor <= line_tol {
        let cov = (1.0 - d_minor / line_tol).clamp(0.0, 1.0) as f32;
        fb.blend_pixel(
            px,
            py,
            params.minor_lin,
            params.minor_alpha * cov * dist_fade,
        );
    }
}

pub(super) fn rasterize_ground_grid(
    scene: &CadScene,
    palette: &ThemePalette,
    aspect: f64,
    key_dir: [f64; 3],
    fb: &mut FrameBuffer,
) {
    if fb.sw == 0 || fb.sh == 0 {
        return;
    }
    let cast_shadow = scene.enable_ground_shadow || scene.shading == ShadingMode::RealisticPbr;
    if !cast_shadow && !scene.show_grid {
        return;
    }

    let dist = norm3(sub3(scene.camera.target, scene.camera.eye)).max(1.0);
    let step_exp = (dist * 0.12).log10().floor();
    let minor_step = 10.0_f64.powf(step_exp).max(1.0);
    let major_step = minor_step * 5.0;
    let fade_radius = dist * 4.5;
    let max_t = fade_radius * 3.0;
    let scene_bounds = if cast_shadow {
        scene.bounding_box()
    } else {
        None
    };

    let params = GroundGridParams {
        target_x: scene.camera.target[0],
        target_y: scene.camera.target[1],
        fade_radius_sq: fade_radius * fade_radius,
        inv_fade_radius: 1.0 / fade_radius,
        max_t_sq: max_t * max_t,
        minor_step,
        major_step,
        inv_minor_step: 1.0 / minor_step,
        inv_major_step: 1.0 / major_step,
        cast_shadow,
        show_grid: scene.show_grid,
        key_dir,
        scene_bounds,
        minor_lin: srgb_to_linear([
            palette.grid_minor[0],
            palette.grid_minor[1],
            palette.grid_minor[2],
        ]),
        major_lin: srgb_to_linear([
            palette.grid_major[0],
            palette.grid_major[1],
            palette.grid_major[2],
        ]),
        minor_alpha: palette.grid_minor[3],
        major_alpha: palette.grid_major[3],
    };

    let aspect = if aspect.is_finite() && aspect > 1e-6 {
        aspect
    } else {
        1.0
    };
    let (s, u, f) = scene.camera.basis();
    let eye = scene.camera.eye;
    let near = scene.camera.near.max(1e-6);
    let far = scene.camera.far.max(near + 1e-3);
    let inv_nf = 1.0 / (far - near);
    let inv_sw = 1.0 / (fb.sw as f64);
    let inv_sh = 1.0 / (fb.sh as f64);
    let sw = fb.sw;
    let sh = fb.sh;

    match scene.camera.projection {
        ProjectionMode::Perspective => {
            let eye_z = eye[2];
            if eye_z == 0.0 {
                return;
            }
            let tan_half = (0.5 * scene.camera.fov_y).tan().max(1e-6);
            let x_scale = aspect * tan_half;
            let dx_vec = scale3(s, 2.0 * inv_sw * x_scale);
            let x_start_vec = scale3(s, (inv_sw - 1.0) * x_scale);
            let far_inv_nf = far * inv_nf;
            let near_over_eye_z = near / eye_z;
            let last_x_f = (sw - 1) as f64;

            for py in 0..sh {
                let ndc_y = 1.0 - 2.0 * (((py as f64) + 0.5) * inv_sh);
                let base_row = add3(add3(f, scale3(u, ndc_y * tan_half)), x_start_vec);
                let z_left = base_row[2];
                let z_right = base_row[2] + last_x_f * dx_vec[2];
                if eye_z * z_left >= 0.0 && eye_z * z_right >= 0.0 {
                    continue;
                }

                let row_start = py * sw;
                let mut dir = base_row;
                for px in 0..sw {
                    let dir_z = dir[2];
                    if eye_z * dir_z < 0.0 && (cast_shadow || dir_z.abs() > 0.0199) {
                        let z_grid = (far_inv_nf * (1.0 + dir_z * near_over_eye_z)) as f32;
                        let idx = row_start + px;
                        if (0.0..=1.0).contains(&z_grid) && z_grid <= fb.depth[idx] {
                            let t_raw = -eye_z / dir_z;
                            if t_raw > 1e-6 {
                                let ray_len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir_z * dir_z;
                                if dir_z * dir_z > 1e-12 * ray_len_sq
                                    && t_raw * t_raw * ray_len_sq <= params.max_t_sq
                                {
                                    let hit_x = eye[0] + dir[0] * t_raw;
                                    let hit_y = eye[1] + dir[1] * t_raw;
                                    let dx_t = hit_x - params.target_x;
                                    let dy_t = hit_y - params.target_y;
                                    let r_dist_sq = dx_t * dx_t + dy_t * dy_t;
                                    if r_dist_sq <= params.fade_radius_sq {
                                        let ray_len = ray_len_sq.sqrt();
                                        let t = t_raw * ray_len;
                                        let horizon_fade = smoothstep_f32(
                                            0.02,
                                            0.22,
                                            (dir_z.abs() / ray_len) as f32,
                                        );
                                        shade_ground_grid_pixel(
                                            px,
                                            py,
                                            hit_x,
                                            hit_y,
                                            r_dist_sq,
                                            t,
                                            horizon_fade,
                                            &params,
                                            fb,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    dir[0] += dx_vec[0];
                    dir[1] += dx_vec[1];
                    dir[2] += dx_vec[2];
                }
            }
        }
        ProjectionMode::Orthographic => {
            if f[2].abs() <= 1e-6 {
                return;
            }
            let ray_len = norm3(f).max(1e-12);
            let horizon_fade = smoothstep_f32(0.02, 0.22, (f[2].abs() / ray_len) as f32);
            if !cast_shadow && horizon_fade <= 0.0 {
                return;
            }
            let inv_fz = -1.0 / f[2];
            let hh = scene.camera.ortho_half_height.max(1e-6);
            let hw = hh * aspect;
            let dx_o = scale3(s, 2.0 * inv_sw * hw);
            let x_start_o = scale3(s, (inv_sw - 1.0) * hw);
            let last_x_f = (sw - 1) as f64;

            for py in 0..sh {
                let ndc_y = 1.0 - 2.0 * (((py as f64) + 0.5) * inv_sh);
                let row_o = add3(add3(eye, scale3(u, ndc_y * hh)), x_start_o);
                let t_left = row_o[2] * inv_fz;
                let t_right = (row_o[2] + last_x_f * dx_o[2]) * inv_fz;
                if (t_left <= 0.0 && t_right <= 0.0) || (t_left > max_t && t_right > max_t) {
                    continue;
                }

                let row_start = py * sw;
                let mut ray_o = row_o;
                for px in 0..sw {
                    let t = ray_o[2] * inv_fz;
                    if t > 0.0 && t <= max_t {
                        let z_grid = ((t - near) * inv_nf) as f32;
                        let idx = row_start + px;
                        if (0.0..=1.0).contains(&z_grid) && z_grid <= fb.depth[idx] {
                            let hit_x = ray_o[0] + f[0] * t;
                            let hit_y = ray_o[1] + f[1] * t;
                            let dx_t = hit_x - params.target_x;
                            let dy_t = hit_y - params.target_y;
                            let r_dist_sq = dx_t * dx_t + dy_t * dy_t;
                            if r_dist_sq <= params.fade_radius_sq {
                                shade_ground_grid_pixel(
                                    px,
                                    py,
                                    hit_x,
                                    hit_y,
                                    r_dist_sq,
                                    t,
                                    horizon_fade,
                                    &params,
                                    fb,
                                );
                            }
                        }
                    }
                    ray_o[0] += dx_o[0];
                    ray_o[1] += dx_o[1];
                    ray_o[2] += dx_o[2];
                }
            }
        }
    }
}

#[inline]
fn sanitize_hud_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 {
        scale.clamp(0.5, 4.0)
    } else {
        1.0
    }
}

pub(super) fn draw_corner_triad_scaled(scene: &CadScene, dpi_scale: f32, fb: &mut FrameBuffer) {
    let ss = fb.ss;
    let scale = sanitize_hud_scale(dpi_scale);
    let logical_w = (fb.sw as f32) / ss;
    let logical_h = (fb.sh as f32) / ss;
    if logical_w < 96.0 * scale || logical_h < 96.0 * scale {
        return;
    }

    let origin = [46.0_f32 * scale, logical_h - 46.0 * scale];
    let axis_len_px = 28.0_f32 * scale;
    let (s, u, f) = scene.camera.basis();
    let (col_x, col_y, col_z, center_col) = match scene.theme {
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
    let mut axes_len = 0usize;
    for (axis, col, lbl, is_z) in raw_axes {
        let sx = dot3(axis, s) as f32;
        let sy = dot3(axis, u) as f32;
        let dx = sx * axis_len_px;
        let dy = -sy * axis_len_px;
        let proj_len = dx.hypot(dy);
        if is_z && scene.camera.projection == ProjectionMode::Orthographic && proj_len < 4.0 * scale
        {
            continue;
        }
        let depth = dot3(axis, scale3(f, -1.0));
        axes[axes_len] = (depth, dx, dy, proj_len, col, lbl);
        axes_len += 1;
    }
    axes[..axes_len].sort_by(|a, b| a.0.total_cmp(&b.0));

    draw_overlay_circle(origin, 2.2 * scale, center_col, 1.0 * scale, true, fb);
    for &(_, dx, dy, proj_len, col, lbl) in &axes[..axes_len] {
        let tip = [origin[0] + dx, origin[1] + dy];
        fb.draw_aa_line(AaLineArgs {
            a: [origin[0] * ss, origin[1] * ss],
            b: [tip[0] * ss, tip[1] * ss],
            za: None,
            zb: None,
            color: col,
            width: 2.0 * scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
        let (lx, ly) = if proj_len > 0.5 * scale {
            let ux = dx / proj_len;
            let uy = dy / proj_len;
            (
                tip[0] + ux * (6.5 * scale) - 2.5 * scale,
                tip[1] + uy * (6.5 * scale) - 3.5 * scale,
            )
        } else {
            (origin[0] + 5.0 * scale, origin[1] - 11.0 * scale)
        };
        draw_bitmap_text(lbl, [lx, ly], col, scale, fb);
    }
}

pub(super) fn draw_body_occluded_edges(
    scene: &CadScene,
    palette: &ThemePalette,
    body: &SceneBody,
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    fb: &mut FrameBuffer,
) {
    let mut edge_selected: BTreeSet<EdgeId> = BTreeSet::new();
    for &(bid, eid) in &scene.selection.selected_edges {
        if bid == body.id {
            edge_selected.insert(eid);
        }
    }

    let base_col = match scene.theme {
        ThemeMode::Dark => palette.rim,
        ThemeMode::Light => palette.crease,
    };
    let hidden_lin = srgb_to_linear([base_col[0], base_col[1], base_col[2]]);

    for edge in body.display_edges() {
        let is_hov = scene.hover.body_id == Some(body.id) && scene.hover.edge_id == Some(edge.edge);
        let is_sel = edge_selected.contains(&edge.edge);
        if !edge.is_sharp || is_hov || is_sel {
            continue;
        }
        let mut dash_offset_px = 0.0_f32;
        for pair in edge.vertex_indices.windows(2) {
            let (Some(&a), Some(&b)) = (
                body.mesh.welded_positions.get(pair[0]),
                body.mesh.welded_positions.get(pair[1]),
            ) else {
                continue;
            };
            if let Some(len_px) = draw_3d_clipped_edge_linear(
                &a,
                &b,
                planes,
                vp,
                LinearEdgeDrawOpts {
                    color_lin: hidden_lin,
                    alpha: 0.45,
                    width: 1.0,
                    dashed: true,
                    dash_offset_px,
                    depth_bias: 2.2e-4,
                    depth_mode: DepthTestMode::OccludedOnly,
                    rim: None,
                },
                fb,
            ) {
                dash_offset_px += len_px;
            }
        }
    }
}

pub(super) fn draw_body_edges(
    scene: &CadScene,
    palette: &ThemePalette,
    body: &SceneBody,
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    depth_mode: DepthTestMode,
    fb: &mut FrameBuffer,
) {
    let mut edge_selected: BTreeSet<EdgeId> = BTreeSet::new();
    for &(bid, eid) in &scene.selection.selected_edges {
        if bid == body.id {
            edge_selected.insert(eid);
        }
    }

    let select_lin = srgb_to_linear([palette.select[0], palette.select[1], palette.select[2]]);
    let hover_lin = srgb_to_linear([palette.hover[0], palette.hover[1], palette.hover[2]]);
    let rim_lin = srgb_to_linear([palette.rim[0], palette.rim[1], palette.rim[2]]);
    let crease_col = if scene.theme == ThemeMode::Dark
        && matches!(
            scene.shading,
            ShadingMode::HiddenLine | ShadingMode::Wireframe
        ) {
        palette.rim
    } else {
        palette.crease
    };
    let crease_lin = srgb_to_linear([crease_col[0], crease_col[1], crease_col[2]]);
    let dark_shaded_rim = (scene.theme == ThemeMode::Dark
        && scene.shading == ShadingMode::ShadedWithEdges)
        .then_some((rim_lin, 0.45_f32, 2.1_f32));
    let tan_alpha = if scene.shading == ShadingMode::Wireframe {
        0.85
    } else {
        0.28
    };
    let tan_lin = srgb_to_linear([palette.tangent[0], palette.tangent[1], palette.tangent[2]]);
    let free_lin = srgb_to_linear([
        palette.free_boundary[0],
        palette.free_boundary[1],
        palette.free_boundary[2],
    ]);

    for edge in body.display_edges() {
        let is_hov = scene.hover.body_id == Some(body.id) && scene.hover.edge_id == Some(edge.edge);
        let is_sel = edge_selected.contains(&edge.edge);

        if !edge.is_sharp && scene.shading == ShadingMode::HiddenLine && !is_hov && !is_sel {
            continue;
        }

        let opts = if is_sel {
            LinearEdgeDrawOpts {
                color_lin: select_lin,
                alpha: palette.select[3],
                width: 2.6,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 3e-4,
                depth_mode,
                rim: None,
            }
        } else if is_hov {
            LinearEdgeDrawOpts {
                color_lin: hover_lin,
                alpha: palette.hover[3],
                width: 2.4,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 3e-4,
                depth_mode,
                rim: None,
            }
        } else if edge.is_sharp {
            LinearEdgeDrawOpts {
                color_lin: crease_lin,
                alpha: crease_col[3],
                width: 1.35,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 2.2e-4,
                depth_mode,
                rim: dark_shaded_rim,
            }
        } else {
            LinearEdgeDrawOpts {
                color_lin: tan_lin,
                alpha: tan_alpha,
                width: 0.9,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 1.5e-4,
                depth_mode,
                rim: None,
            }
        };

        for pair in edge.vertex_indices.windows(2) {
            let (Some(&a), Some(&b)) = (
                body.mesh.welded_positions.get(pair[0]),
                body.mesh.welded_positions.get(pair[1]),
            ) else {
                continue;
            };
            let _ = draw_3d_clipped_edge_linear(&a, &b, planes, vp, opts, fb);
        }
    }

    // Bright magenta free-boundary edges on open surfaces.
    for &(a, b) in &body.open_boundary_edges {
        let _ = draw_3d_clipped_edge_linear(
            &a,
            &b,
            planes,
            vp,
            LinearEdgeDrawOpts {
                color_lin: free_lin,
                alpha: palette.free_boundary[3],
                width: 2.2,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 3.2e-4,
                depth_mode,
                rim: None,
            },
            fb,
        );
    }
}

pub(super) fn draw_3d_clipped_edge(
    a_in: &[f64; 3],
    b_in: &[f64; 3],
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    opts: EdgeDrawOpts,
    fb: &mut FrameBuffer,
) -> Option<f32> {
    let color_lin = srgb_to_linear([opts.color[0], opts.color[1], opts.color[2]]);
    draw_3d_clipped_edge_linear(
        a_in,
        b_in,
        planes,
        vp,
        LinearEdgeDrawOpts {
            color_lin,
            alpha: opts.color[3],
            width: opts.width,
            dashed: opts.dashed,
            dash_offset_px: opts.dash_offset_px,
            depth_bias: opts.depth_bias,
            depth_mode: opts.depth_mode,
            rim: None,
        },
        fb,
    )
}

pub(super) fn draw_3d_clipped_edge_linear(
    a_in: &[f64; 3],
    b_in: &[f64; 3],
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    opts: LinearEdgeDrawOpts,
    fb: &mut FrameBuffer,
) -> Option<f32> {
    let mut a = *a_in;
    let mut b = *b_in;
    for plane in planes {
        if !plane.enabled {
            continue;
        }
        let da = plane.signed_distance(a);
        let db = plane.signed_distance(b);
        if (da > 1e-9 && db >= -1e-12) || (db > 1e-9 && da >= -1e-12) {
            return None;
        }
        if da > 1e-9 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            a = add3(a, scale3(sub3(b, a), t));
        } else if db > 1e-9 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            b = add3(a, scale3(sub3(b, a), t));
        }
    }

    let mut ca = mul_mat4_vec4(vp, [a[0], a[1], a[2], 1.0]);
    let mut cb = mul_mat4_vec4(vp, [b[0], b[1], b[2], 1.0]);
    for pass in 0..2 {
        let (da, db) = if pass == 0 {
            (ca[3] - 1e-5, cb[3] - 1e-5)
        } else {
            (ca[2], cb[2])
        };
        if da < 0.0 && db < 0.0 {
            return None;
        }
        if da < 0.0 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            ca = lerp4(ca, cb, t);
        } else if db < 0.0 {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            cb = lerp4(ca, cb, t);
        }
    }
    if ca[3] < 1e-5 || cb[3] < 1e-5 {
        return None;
    }

    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;
    let sx0 = ((ca[0] / ca[3] + 1.0) * 0.5 * sw_f) as f32;
    let sy0 = ((1.0 - ca[1] / ca[3]) * 0.5 * sh_f) as f32;
    let sx1 = ((cb[0] / cb[3] + 1.0) * 0.5 * sw_f) as f32;
    let sy1 = ((1.0 - cb[1] / cb[3]) * 0.5 * sh_f) as f32;
    let seg_len_px = (sx1 - sx0).hypot(sy1 - sy0) / fb.ss;
    let use_depth = !matches!(opts.depth_mode, DepthTestMode::None);

    fb.draw_aa_line_linear(LinearAaLineArgs {
        a: [sx0, sy0],
        b: [sx1, sy1],
        za: use_depth.then_some((ca[2] / ca[3]) as f32),
        zb: use_depth.then_some((cb[2] / cb[3]) as f32),
        color_lin: opts.color_lin,
        alpha: opts.alpha,
        width: opts.width,
        dashed: opts.dashed,
        dash_offset_px: opts.dash_offset_px,
        depth_bias: opts.depth_bias,
        depth_mode: opts.depth_mode,
        rim: opts.rim,
    });
    Some(seg_len_px)
}

#[inline]
fn lerp4(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

/// Clamps every [`OverlayPrimitive::DimensionCallout`] pill rect against all four viewport
/// edges (`[12, w - pill_w - 12]`, `[56, h - pill_h - 14]` scaled by `dpi_scale`) and runs a
/// greedy vertical separation pass so overlapping callout pills never collide.
///
/// Returns `(resolved_text_pos, [x0, y0, x1, y1])` for each `DimensionCallout` in input order.
pub(super) fn resolve_callout_pill_rects(
    primitives: &[OverlayPrimitive],
    vp_w: f32,
    vp_h: f32,
    dpi_scale: f32,
) -> Vec<([f32; 2], [f32; 4])> {
    let hud_scale = sanitize_hud_scale(dpi_scale);
    let font_size_px = 13.0 * hud_scale;
    let pad_x = (0.55 * font_size_px).max(6.0);
    let pad_y = (0.32 * font_size_px).max(4.0);
    let margin_x = 12.0 * hud_scale;
    let margin_top = 56.0 * hud_scale;
    let margin_bottom = 14.0 * hud_scale;
    let gap_x = 2.0 * hud_scale;
    let gap_y = 4.0 * hud_scale;

    struct CalloutItem {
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
            out.push((
                *text_pos,
                [text_pos[0], text_pos[1], text_pos[0], text_pos[1]],
            ));
            if label.is_empty() || vp_w <= 0.0 || vp_h <= 0.0 {
                continue;
            }
            let (txt_w, txt_h) = measure_orlo_mono(label, font_size_px);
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
            items.push(CalloutItem {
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

        let rect = [x0, y0, x1, y0 + item.h];
        placed.push(rect);
        out[item.idx] = ([x0 + pad_x, y0 + pad_y], rect);
    }

    out
}

pub(super) fn draw_overlay_scene(
    overlay: &OverlayScene,
    theme: ThemeMode,
    dpi_scale: f32,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let hud_scale = sanitize_hud_scale(dpi_scale);
    let vp_w = (fb.sw as f32) / ss.max(1.0);
    let vp_h = (fb.sh as f32) / ss.max(1.0);
    let resolved_callouts = resolve_callout_pill_rects(&overlay.primitives, vp_w, vp_h, dpi_scale);
    let mut callout_idx = 0usize;

    for prim in &overlay.primitives {
        match prim {
            OverlayPrimitive::PolygonFill {
                outer,
                holes,
                color,
            } => {
                draw_overlay_polygon(outer, holes, *color, fb);
            }
            OverlayPrimitive::Line {
                start,
                end,
                color,
                width,
                dashed,
            } => {
                fb.draw_aa_line(AaLineArgs {
                    a: [start[0] * ss, start[1] * ss],
                    b: [end[0] * ss, end[1] * ss],
                    za: None,
                    zb: None,
                    color: *color,
                    width: *width,
                    dashed: *dashed,
                    dash_offset_px: 0.0,
                    depth_bias: 0.0,
                    depth_mode: DepthTestMode::None,
                });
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
                    fb.draw_aa_line(AaLineArgs {
                        a: [pair[0][0] * ss, pair[0][1] * ss],
                        b: [pair[1][0] * ss, pair[1][1] * ss],
                        za: None,
                        zb: None,
                        color: *color,
                        width: *width,
                        dashed: *dashed,
                        dash_offset_px,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                    dash_offset_px += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
                }
                if *closed
                    && points.len() >= 2
                    && let (Some(&first), Some(&last)) = (points.first(), points.last())
                {
                    fb.draw_aa_line(AaLineArgs {
                        a: [last[0] * ss, last[1] * ss],
                        b: [first[0] * ss, first[1] * ss],
                        za: None,
                        zb: None,
                        color: *color,
                        width: *width,
                        dashed: *dashed,
                        dash_offset_px,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                }
            }
            OverlayPrimitive::Circle {
                center,
                radius,
                color,
                width,
                filled,
            } => {
                draw_overlay_circle(*center, *radius, *color, *width, *filled, fb);
            }
            OverlayPrimitive::DimensionCallout {
                anchor_a,
                anchor_b,
                text_pos,
                label,
                color,
            } => {
                fb.draw_aa_line(AaLineArgs {
                    a: [anchor_a[0] * ss, anchor_a[1] * ss],
                    b: [anchor_b[0] * ss, anchor_b[1] * ss],
                    za: None,
                    zb: None,
                    color: *color,
                    width: 1.25,
                    dashed: true,
                    dash_offset_px: 0.0,
                    depth_bias: 0.0,
                    depth_mode: DepthTestMode::None,
                });
                let resolved_pos = resolved_callouts
                    .get(callout_idx)
                    .map_or(*text_pos, |&(pos, _)| pos);
                callout_idx += 1;
                draw_callout_pill_text(label, resolved_pos, *color, 13.0 * hud_scale, theme, fb);
            }
            OverlayPrimitive::TriadGizmo {
                origin,
                x_tip,
                y_tip,
                z_tip,
            } => {
                let center_col = match theme {
                    ThemeMode::Dark => [0.85_f32, 0.88, 0.92, 0.95],
                    ThemeMode::Light => [0.20_f32, 0.25, 0.33, 0.95],
                };
                draw_overlay_circle(
                    *origin,
                    2.2 * hud_scale,
                    center_col,
                    1.0 * hud_scale,
                    true,
                    fb,
                );
                let axes = [
                    (*x_tip, [0.95_f32, 0.25, 0.25, 1.0], "X"),
                    (*y_tip, [0.22_f32, 0.85, 0.40, 1.0], "Y"),
                    (*z_tip, [0.25_f32, 0.58, 0.98, 1.0], "Z"),
                ];
                for (tip, col, lbl) in axes {
                    fb.draw_aa_line(AaLineArgs {
                        a: [origin[0] * ss, origin[1] * ss],
                        b: [tip[0] * ss, tip[1] * ss],
                        za: None,
                        zb: None,
                        color: col,
                        width: 2.0 * hud_scale,
                        dashed: false,
                        dash_offset_px: 0.0,
                        depth_bias: 0.0,
                        depth_mode: DepthTestMode::None,
                    });
                    draw_bitmap_text(
                        lbl,
                        [tip[0] + 4.0 * hud_scale, tip[1] - 4.0 * hud_scale],
                        col,
                        hud_scale,
                        fb,
                    );
                }
            }
            OverlayPrimitive::Badge {
                pos,
                kind,
                color,
                compact,
            } => {
                draw_badge(*pos, *kind, *color, *compact, hud_scale, fb);
            }
        }
    }
}

pub(super) fn draw_overlay_polygon(
    outer: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    color: [f32; 4],
    fb: &mut FrameBuffer,
) {
    if outer.len() < 3 || color[3] <= 0.0 {
        return;
    }
    let ss = fb.ss;
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in outer.iter().chain(holes.iter().flatten()) {
        min_x = min_x.min(x * ss);
        max_x = max_x.max(x * ss);
        min_y = min_y.min(y * ss);
        max_y = max_y.max(y * ss);
    }
    if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
        return;
    }

    let Some((x0, x1)) = clamp_inclusive_pixel_bounds(min_x, max_x, fb.sw) else {
        return;
    };
    let Some((y0, y1)) = clamp_inclusive_pixel_bounds(min_y, max_y, fb.sh) else {
        return;
    };

    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);

    for py in y0..=y1 {
        let fy = ((py as f32) + 0.5) / ss;
        for px in x0..=x1 {
            let fx = ((px as f32) + 0.5) / ss;
            if point_in_polygon_even_odd_f32([fx, fy], outer, holes) {
                fb.blend_pixel(px, py, col_lin, alpha);
            }
        }
    }
}

fn point_in_polygon_even_odd_f32(
    pt: [f32; 2],
    outer: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
) -> bool {
    let mut crossings = count_ray_crossings_2d_f32(pt, outer);
    for hole in holes {
        if hole.len() >= 3 {
            crossings += count_ray_crossings_2d_f32(pt, hole);
        }
    }
    (crossings & 1) == 1
}

#[inline]
fn point_in_poly_2d_f32(pt: [f32; 2], ring: &[[f32; 2]]) -> bool {
    (count_ray_crossings_2d_f32(pt, ring) & 1) == 1
}

fn count_ray_crossings_2d_f32(pt: [f32; 2], ring: &[[f32; 2]]) -> usize {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut crossings = 0usize;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if (a[1] > pt[1]) != (b[1] > pt[1]) {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                crossings += 1;
            }
        }
    }
    crossings
}

pub(super) fn draw_overlay_circle(
    center: [f32; 2],
    radius: f32,
    color: [f32; 4],
    width: f32,
    filled: bool,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let cx = center[0] * ss;
    let cy = center[1] * ss;
    let r = radius * ss;
    let half_w = (0.5 * width * ss).max(0.5);
    let pad = r + half_w + 1.5;

    let Some((x0, x1)) = clamp_inclusive_pixel_bounds(cx - pad, cx + pad, fb.sw) else {
        return;
    };
    let Some((y0, y1)) = clamp_inclusive_pixel_bounds(cy - pad, cy + pad, fb.sh) else {
        return;
    };

    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let base_a = color[3].clamp(0.0, 1.0);
    for py in y0..=y1 {
        let fy = (py as f32) + 0.5;
        for px in x0..=x1 {
            let fx = (px as f32) + 0.5;
            let d = (fx - cx).hypot(fy - cy);
            let cov = if filled {
                (r + 0.65 - d).clamp(0.0, 1.0)
            } else {
                (half_w + 0.65 - (d - r).abs()).clamp(0.0, 1.0)
            };
            if cov > 0.0 {
                fb.blend_pixel(px, py, col_lin, base_a * cov);
            }
        }
    }
}

fn draw_badge(
    pos: [f32; 2],
    _kind: BadgeKind,
    color: [f32; 4],
    compact: bool,
    dpi_scale: f32,
    fb: &mut FrameBuffer,
) {
    let hud_scale = sanitize_hud_scale(dpi_scale);
    let r = (if compact { 3.0 } else { 4.2 }) * hud_scale;
    draw_overlay_circle(pos, r, [0.08, 0.10, 0.14, 0.85], 1.0 * hud_scale, true, fb);
    draw_overlay_circle(pos, r, color, 1.4 * hud_scale, false, fb);
}

const VIEWCUBE_SIZE: f32 = 76.0;
const VIEWCUBE_MARGIN: f32 = 12.0;
const VIEWCUBE_CUBE_HALF_RATIO: f32 = 0.28;
const VIEWCUBE_EDGE_THRESHOLD: f32 = 0.68;
const VIEWCUBE_CORNERS_3D: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

pub(super) fn draw_viewcube_scaled(scene: &CadScene, dpi_scale: f32, fb: &mut FrameBuffer) {
    let ss = fb.ss;
    let scale = sanitize_hud_scale(dpi_scale);
    let size = VIEWCUBE_SIZE * scale;
    let margin = VIEWCUBE_MARGIN * scale;
    let logical_w = (fb.sw as f32) / ss;
    let logical_h = (fb.sh as f32) / ss;
    if logical_w < size + margin * 2.0 || logical_h < size + margin * 2.0 {
        return;
    }

    let center_log = [logical_w - margin - size * 0.5, margin + size * 0.5];
    if scene.viewcube_hovered {
        let palette = ThemePalette::for_mode(scene.theme);
        let halo_r = 0.50 * size;
        let halo_fill = [palette.hover[0], palette.hover[1], palette.hover[2], 0.16];
        draw_overlay_circle(center_log, halo_r, halo_fill, 1.0 * scale, true, fb);
        draw_overlay_circle(center_log, halo_r, palette.hover, 1.6 * scale, false, fb);
    }

    let cx = center_log[0] * ss;
    let cy = center_log[1] * ss;
    let cube_half = VIEWCUBE_CUBE_HALF_RATIO * size * ss;

    let (s, u, f) = scene.camera.basis();
    let proj_corner = |c: [f64; 3]| -> [f32; 3] {
        let sx = dot3(c, s) as f32;
        let sy = dot3(c, u) as f32;
        let sz = dot3(c, f) as f32;
        [cx + sx * cube_half, cy - sy * cube_half, sz]
    };
    let pts: [[f32; 3]; 8] = VIEWCUBE_CORNERS_3D.map(proj_corner);

    let faces: [([usize; 4], [f64; 3], &str); 6] = [
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], "F"),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0], "B"),
        ([3, 0, 4, 7], [-1.0, 0.0, 0.0], "L"),
        ([1, 2, 6, 5], [1.0, 0.0, 0.0], "R"),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], "T"),
        ([3, 2, 1, 0], [0.0, 0.0, -1.0], "D"),
    ];

    let mut visible_faces: [(f64, [usize; 4], &str); 6] = [(0.0, [0; 4], ""); 6];
    let mut visible_len = 0usize;
    for (idxs, normal, lbl) in faces {
        let facing = dot3(normal, scale3(f, -1.0));
        if facing > 0.02 {
            visible_faces[visible_len] = (facing, idxs, lbl);
            visible_len += 1;
        }
    }
    visible_faces[..visible_len].sort_by(|a, b| a.0.total_cmp(&b.0));

    let (base_fill, border_col, text_col) = crate::theme::viewcube_colors(scene.theme);
    let vc_x0 = logical_w - margin - size;
    let vc_x1 = logical_w - margin;
    let vc_y0 = margin;
    let vc_y1 = margin + size;

    for &(facing, idxs, lbl) in &visible_faces[..visible_len] {
        let quad = [
            [pts[idxs[0]][0], pts[idxs[0]][1]],
            [pts[idxs[1]][0], pts[idxs[1]][1]],
            [pts[idxs[2]][0], pts[idxs[2]][1]],
            [pts[idxs[3]][0], pts[idxs[3]][1]],
        ];
        let shade = 0.72 + 0.28 * (facing as f32);
        let fill_lin = srgb_to_linear([
            base_fill[0] * shade,
            base_fill[1] * shade,
            base_fill[2] * shade,
        ]);
        fill_screen_quad(&quad, fill_lin, 0.92, fb);
        for k in 0..4 {
            fb.draw_aa_line(AaLineArgs {
                a: quad[k],
                b: quad[(k + 1) % 4],
                za: None,
                zb: None,
                color: border_col,
                width: 1.0 * scale,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        if facing > 0.25 {
            let quad_log = quad.map(|p| [p[0] / ss, p[1] / ss]);
            let q_cx = 0.25 * (quad_log[0][0] + quad_log[1][0] + quad_log[2][0] + quad_log[3][0]);
            let q_cy = 0.25 * (quad_log[0][1] + quad_log[1][1] + quad_log[2][1] + quad_log[3][1]);
            let f_min_x = quad_log.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let f_max_x = quad_log
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max);
            let f_min_y = quad_log.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let f_max_y = quad_log
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max);

            let font_px = 14.0_f32 * scale;
            let (glyph_w, line_h) = crate::bitmap_font::measure_orlo_mono(lbl, font_px);
            let glyph_h = (font_px * 0.72).max(7.0 * scale);
            let face_margin = 1.5_f32 * scale;
            let pad = 1.0_f32 * scale;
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
                let padded_corners = [
                    [gx - pad, gy - pad],
                    [gx + glyph_w + pad, gy - pad],
                    [gx + glyph_w + pad, gy + glyph_h + pad],
                    [gx - pad, gy + glyph_h + pad],
                ];
                if padded_corners
                    .iter()
                    .all(|&pt| point_in_poly_2d_f32(pt, &quad_log))
                {
                    let draw_y = gy - (line_h - glyph_h) * 0.35;
                    draw_orlo_text_px(lbl, [gx.round(), draw_y.round()], text_col, font_px, fb);
                }
            }
        }
    }
}

fn fill_screen_quad(quad: &[[f32; 2]; 4], col_lin: [f32; 3], alpha: f32, fb: &mut FrameBuffer) {
    let min_xf = quad.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_xf = quad.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_yf = quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_yf = quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(min_xf, max_xf, fb.sw) else {
        return;
    };
    let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(min_yf, max_yf, fb.sh) else {
        return;
    };

    for py in min_y..=max_y {
        let fy = (py as f32) + 0.5;
        for px in min_x..=max_x {
            let fx = (px as f32) + 0.5;
            if point_in_poly_2d_f32([fx, fy], quad) {
                fb.blend_pixel(px, py, col_lin, alpha);
            }
        }
    }
}

pub(super) fn bitmap_text_width(text: &str, scale: f32) -> f32 {
    measure_orlo_mono(text, legacy_scale_to_font_px(scale)).0
}

/// Draws a theme-aware rounded backdrop pill with a `1px` border behind floating 3D
/// callout labels so text meets WCAG AA contrast in both Dark and Light modes.
fn draw_callout_pill_text(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    font_size_px: f32,
    theme: ThemeMode,
    fb: &mut FrameBuffer,
) {
    if text.is_empty() {
        return;
    }
    let (txt_w, txt_h) = measure_orlo_mono(text, font_size_px);
    let pad_x = (0.55 * font_size_px).max(6.0);
    let pad_y = (0.32 * font_size_px).max(4.0);
    let radius = (0.35 * font_size_px).max(4.0);
    let x0 = pos_px[0] - pad_x;
    let y0 = pos_px[1] - pad_y;
    let x1 = pos_px[0] + txt_w + pad_x;
    let y1 = pos_px[1] + txt_h + pad_y;

    let (pill_bg, pill_border, text_col) = crate::theme::callout_pill_colors(theme, color);
    draw_rounded_pill_px(fb, x0, y0, x1, y1, radius, pill_bg, pill_border);
    draw_orlo_text_px(text, pos_px, text_col, font_size_px, fb);
}

#[allow(clippy::too_many_arguments)]
fn draw_rounded_pill_px(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    fill_rgba: [f32; 4],
    border_rgba: [f32; 4],
) {
    let ss = fb.ss;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = (0.5 * (x1 - x0)).max(1.0);
    let hy = (0.5 * (y1 - y0)).max(1.0);
    let r = radius.clamp(0.0, hx.min(hy));

    let ix0 = (((x0 - 1.0) * ss).floor() as isize).max(0) as usize;
    let ix1 = (((x1 + 1.0) * ss).ceil() as isize)
        .min(fb.sw as isize)
        .max(0) as usize;
    let iy0 = (((y0 - 1.0) * ss).floor() as isize).max(0) as usize;
    let iy1 = (((y1 + 1.0) * ss).ceil() as isize)
        .min(fb.sh as isize)
        .max(0) as usize;

    let fill_lin = srgb_to_linear([fill_rgba[0], fill_rgba[1], fill_rgba[2]]);
    let fill_a = fill_rgba[3].clamp(0.0, 1.0);
    let border_lin = srgb_to_linear([border_rgba[0], border_rgba[1], border_rgba[2]]);
    let border_a = border_rgba[3].clamp(0.0, 1.0);

    for py in iy0..iy1 {
        let ly = ((py as f32) + 0.5) / ss;
        for px in ix0..ix1 {
            let lx = ((px as f32) + 0.5) / ss;
            let qx = (lx - cx).abs() - (hx - r);
            let qy = (ly - cy).abs() - (hy - r);
            let sd = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r;
            if sd > 0.5 {
                continue;
            }
            let outer_cov = (0.5 - sd).clamp(0.0, 1.0);
            fb.blend_pixel(px, py, fill_lin, fill_a * outer_cov);
            if sd > -1.25 {
                let inner_cov = ((sd + 1.25) / 0.5).clamp(0.0, 1.0);
                let border_cov = outer_cov * inner_cov;
                if border_cov > 0.0 {
                    fb.blend_pixel(px, py, border_lin, border_a * border_cov);
                }
            }
        }
    }
}

pub(super) fn draw_bitmap_text(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    scale: f32,
    fb: &mut FrameBuffer,
) {
    draw_orlo_text_px(text, pos_px, color, legacy_scale_to_font_px(scale), fb);
}

fn draw_orlo_text_px(
    text: &str,
    pos_px: [f32; 2],
    color: [f32; 4],
    font_size_px: f32,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);
    let sw = fb.sw as i32;
    let sh = fb.sh as i32;
    rasterize_orlo_mono_pixels(
        text,
        [pos_px[0] * ss, pos_px[1] * ss],
        font_size_px * ss,
        |px, py, cov| {
            if px >= 0 && px < sw && py >= 0 && py < sh {
                fb.blend_pixel(px as usize, py as usize, col_lin, alpha * cov);
            }
        },
    );
}

pub(super) fn fill_rect_px(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
) {
    let ss = fb.ss;
    let ix0 = ((x0 * ss).floor() as isize).max(0) as usize;
    let ix1 = ((x1 * ss).ceil() as isize).min(fb.sw as isize).max(0) as usize;
    let iy0 = ((y0 * ss).floor() as isize).max(0) as usize;
    let iy1 = ((y1 * ss).ceil() as isize).min(fb.sh as isize).max(0) as usize;
    let col_lin = srgb_to_linear([color[0], color[1], color[2]]);
    let alpha = color[3].clamp(0.0, 1.0);
    for py in iy0..iy1 {
        for px in ix0..ix1 {
            fb.blend_pixel(px, py, col_lin, alpha);
        }
    }
}

pub(super) fn stroke_rect_px(
    fb: &mut FrameBuffer,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 4],
    width: f32,
) {
    let ss = fb.ss;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        fb.draw_aa_line(AaLineArgs {
            a: [a[0] * ss, a[1] * ss],
            b: [b[0] * ss, b[1] * ss],
            za: None,
            zb: None,
            color,
            width,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
    }
}

pub(super) fn draw_scalar_colorbar(
    legend: &ScalarColorbar,
    fea_post: &FeaPostConfig,
    theme: ThemeMode,
    has_viewcube: bool,
    dpi_scale: f32,
    fb: &mut FrameBuffer,
) {
    let ss = fb.ss;
    let logical_w = (fb.sw as f32) / ss;
    let logical_h = (fb.sh as f32) / ss;
    let hud_scale = dpi_scale.clamp(0.5, 4.0);
    let Some([x0, y0, x1, y1]) = crate::scene::scalar_colorbar_rect(
        legend.safety_factor.is_some(),
        has_viewcube,
        logical_w,
        logical_h,
        hud_scale,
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

    fill_rect_px(fb, x0, y0, x1, y1, bg_col);
    stroke_rect_px(fb, x0, y0, x1, y1, border_col, 1.0 * hud_scale);

    let header = format!("{} ({})", legend.title, legend.unit);
    draw_orlo_text_px(
        &header,
        [x0 + 10.0 * hud_scale, y0 + 9.0 * hud_scale],
        fg_col,
        12.0 * hud_scale,
        fb,
    );

    let bar_x0 = x0 + 12.0 * hud_scale;
    let bar_x1 = bar_x0 + 22.0 * hud_scale;
    let bar_y0 = y0 + 32.0 * hud_scale;
    let bar_y1 = y1
        - (if legend.safety_factor.is_some() {
            42.0
        } else {
            16.0
        }) * hud_scale;
    let bar_h = (bar_y1 - bar_y0).max(40.0 * hud_scale);

    // Smooth vertical gradient bar.
    let iy0 = ((bar_y0 * ss).floor() as isize).max(0) as usize;
    let iy1 = ((bar_y1 * ss).ceil() as isize).min(fb.sh as isize).max(0) as usize;
    let ix0 = ((bar_x0 * ss).floor() as isize).max(0) as usize;
    let ix1 = ((bar_x1 * ss).ceil() as isize).min(fb.sw as isize).max(0) as usize;
    let span_y = (iy1.saturating_sub(iy0)).max(1) as f32;
    for py in iy0..iy1 {
        let t = 1.0 - ((py - iy0) as f32) / span_y;
        let srgb = if fea_post.plot_mode == FeaPlotMode::FactorOfSafety {
            let val = legend.min_val + t * (legend.max_val - legend.min_val);
            colormap_fos(f64::from(val), fea_post.fos_threshold)
        } else {
            fea_colormap_srgb(t)
        };
        let col_lin = srgb_to_linear(srgb);
        for px in ix0..ix1 {
            fb.blend_pixel(px, py, col_lin, 1.0);
        }
    }
    stroke_rect_px(
        fb,
        bar_x0,
        bar_y0,
        bar_x1,
        bar_y1,
        border_col,
        1.0 * hud_scale,
    );

    // 5 tick marks + numeric values + MAX/MIN badges.
    for i in 0..=4 {
        let frac = (i as f32) / 4.0;
        let ty = bar_y0 + frac * bar_h;
        let val = legend.max_val - frac * (legend.max_val - legend.min_val);
        fb.draw_aa_line(AaLineArgs {
            a: [bar_x1 * ss, ty * ss],
            b: [(bar_x1 + 4.0 * hud_scale) * ss, ty * ss],
            za: None,
            zb: None,
            color: muted_col,
            width: 1.0 * hud_scale,
            dashed: false,
            dash_offset_px: 0.0,
            depth_bias: 0.0,
            depth_mode: DepthTestMode::None,
        });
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
        draw_orlo_text_px(
            &tick_lbl,
            [bar_x1 + 9.0 * hud_scale, ty - 6.0 * hud_scale],
            tick_col,
            11.5 * hud_scale,
            fb,
        );
    }

    if let Some(sf) = legend.safety_factor {
        let badge_y0 = bar_y1 + 10.0 * hud_scale;
        let badge_y1 = badge_y0 + 24.0 * hud_scale;
        let (sf_lbl, fill_col, border_col, text_col) =
            crate::scene::scalar_colorbar_sf_badge(sf, fea_post.fos_threshold);
        fill_rect_px(
            fb,
            x0 + 8.0 * hud_scale,
            badge_y0,
            x1 - 8.0 * hud_scale,
            badge_y1,
            fill_col,
        );
        stroke_rect_px(
            fb,
            x0 + 8.0 * hud_scale,
            badge_y0,
            x1 - 8.0 * hud_scale,
            badge_y1,
            border_col,
            1.0 * hud_scale,
        );
        draw_orlo_text_px(
            &sf_lbl,
            [x0 + 16.0 * hud_scale, badge_y0 + 5.0 * hud_scale],
            text_col,
            11.5 * hud_scale,
            fb,
        );
    }
}

fn clip_segment_to_rect(
    a: [f32; 2],
    b: [f32; 2],
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> Option<(f32, f32)> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for (p, q) in [
        (-dx, a[0] - min_x),
        (dx, max_x - a[0]),
        (-dy, a[1] - min_y),
        (dy, max_y - a[1]),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((t0, t1))
}

pub(super) fn draw_chain_line(
    fb: &mut FrameBuffer,
    a: [f32; 2],
    b: [f32; 2],
    color: [f32; 4],
    width: f32,
) {
    if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
        return;
    }
    let ss = fb.ss;
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let total = dx.hypot(dy);
    if !total.is_finite() || total < 1e-3 {
        return;
    }
    let vp_w = (fb.sw as f32) / ss.max(1.0);
    let vp_h = (fb.sh as f32) / ss.max(1.0);
    let Some((t0, t1)) = clip_segment_to_rect(a, b, -32.0, -32.0, vp_w + 32.0, vp_h + 32.0) else {
        return;
    };
    let clipped_a = [a[0] + dx * t0, a[1] + dy * t0];
    let clipped_b = [a[0] + dx * t1, a[1] + dy * t1];
    let cdx = clipped_b[0] - clipped_a[0];
    let cdy = clipped_b[1] - clipped_a[1];
    let clipped_total = cdx.hypot(cdy);
    if !clipped_total.is_finite() || clipped_total < 1e-3 {
        return;
    }
    let ux = cdx / clipped_total;
    let uy = cdy / clipped_total;
    let pattern: [(f32, bool); 4] = [(12.0, true), (3.5, false), (2.5, true), (3.5, false)];
    let mut dist = 0.0_f32;
    let mut idx = 0usize;
    while dist < clipped_total {
        let (seg_len, draw_on) = pattern[idx % pattern.len()];
        let next = (dist + seg_len).min(clipped_total);
        if next <= dist {
            break;
        }
        if draw_on {
            fb.draw_aa_line(AaLineArgs {
                a: [
                    (clipped_a[0] + ux * dist) * ss,
                    (clipped_a[1] + uy * dist) * ss,
                ],
                b: [
                    (clipped_a[0] + ux * next) * ss,
                    (clipped_a[1] + uy * next) * ss,
                ],
                za: None,
                zb: None,
                color,
                width,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 0.0,
                depth_mode: DepthTestMode::None,
            });
        }
        dist = next;
        idx += 1;
    }
}

pub(super) fn draw_arrowhead(
    fb: &mut FrameBuffer,
    tip: [f32; 2],
    dir: [f32; 2],
    color: [f32; 4],
    scale: f32,
) {
    let len = dir[0].hypot(dir[1]);
    if len < 1e-4 {
        return;
    }
    let s = scale.clamp(0.5, 4.0);
    let ux = dir[0] / len;
    let uy = dir[1] / len;
    let px = -uy;
    let py = ux;
    let arrow_len = 7.5_f32 * s;
    let half_w = 2.6_f32 * s;
    let base = [tip[0] - ux * arrow_len, tip[1] - uy * arrow_len];
    let p1 = [base[0] + px * half_w, base[1] + py * half_w];
    let p2 = [base[0] - px * half_w, base[1] - py * half_w];
    draw_overlay_polygon(&[tip, p1, p2], &[], color, fb);
}

#[inline]
fn point_in_convex_quad_2d(pt: [f32; 2], quad: &[[f32; 2]; 4]) -> bool {
    let mut has_pos = false;
    let mut has_neg = false;
    let eps = 1e-3_f32;
    for k in 0..4 {
        let a = quad[k];
        let b = quad[(k + 1) % 4];
        let cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]);
        if cross > eps {
            has_pos = true;
        } else if cross < -eps {
            has_neg = true;
        }
        if has_pos && has_neg {
            return false;
        }
    }
    has_pos || has_neg
}

/// Sub-region of the top-right ViewCube HUD widget under a pointer coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewCubeRegion {
    /// Central face zone snapping to one of the 6 orthogonal [`StandardView`] directions.
    Face(StandardView),
    /// Edge chamfer zone between two orthogonal faces, encoded by signed `{-1, 0, 1}` axes.
    Edge([i8; 3]),
    /// Corner vertex zone between three orthogonal faces, encoded by signed `{-1, 1}` axes.
    Corner([i8; 3]),
}

/// Detailed hit-test result for the top-right ViewCube widget with 26-direction snap support.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCubeHit {
    /// Resolved ViewCube face, edge, or corner sub-region.
    pub region: ViewCubeRegion,
    /// Unit world-space direction vector from target toward eye for camera snapping.
    pub direction: [f64; 3],
    /// Suggested world-space camera up vector for snapping without polar singularity.
    pub up: [f64; 3],
    /// Matching [`StandardView`] when `region` is [`ViewCubeRegion::Face`], or `None` for edges/corners.
    pub face: Option<StandardView>,
}

fn hit_test_viewcube_with_face(
    camera: &OrbitCamera,
    vp_w: u32,
    vp_h: u32,
    px: f32,
    py: f32,
    dpi_scale: f32,
) -> Option<(StandardView, ViewCubeHit)> {
    if !px.is_finite() || !py.is_finite() {
        return None;
    }
    let scale = sanitize_hud_scale(dpi_scale);
    let size = VIEWCUBE_SIZE * scale;
    let margin = VIEWCUBE_MARGIN * scale;
    let w = vp_w as f32;
    let h = vp_h as f32;
    if w < size + margin * 2.0 || h < size + margin * 2.0 {
        return None;
    }

    let cx = w - margin - size * 0.5;
    let cy = margin + size * 0.5;
    if px < cx - size * 0.5 || px > cx + size * 0.5 || py < cy - size * 0.5 || py > cy + size * 0.5
    {
        return None;
    }

    let cube_half = VIEWCUBE_CUBE_HALF_RATIO * size;
    let (s, u, f) = camera.basis();
    let pts: [[f32; 2]; 8] = VIEWCUBE_CORNERS_3D.map(|c| {
        let sx = dot3(c, s) as f32;
        let sy = dot3(c, u) as f32;
        [cx + sx * cube_half, cy - sy * cube_half]
    });

    #[derive(Clone, Copy)]
    struct FaceDef {
        idxs: [usize; 4],
        normal: [i8; 3],
        u_dir: [i8; 3],
        v_dir: [i8; 3],
        view: StandardView,
    }
    let faces = [
        FaceDef {
            idxs: [0, 1, 5, 4],
            normal: [0, -1, 0],
            u_dir: [1, 0, 0],
            v_dir: [0, 0, 1],
            view: StandardView::Front,
        },
        FaceDef {
            idxs: [2, 3, 7, 6],
            normal: [0, 1, 0],
            u_dir: [-1, 0, 0],
            v_dir: [0, 0, 1],
            view: StandardView::Back,
        },
        FaceDef {
            idxs: [3, 0, 4, 7],
            normal: [-1, 0, 0],
            u_dir: [0, -1, 0],
            v_dir: [0, 0, 1],
            view: StandardView::Left,
        },
        FaceDef {
            idxs: [1, 2, 6, 5],
            normal: [1, 0, 0],
            u_dir: [0, 1, 0],
            v_dir: [0, 0, 1],
            view: StandardView::Right,
        },
        FaceDef {
            idxs: [4, 5, 6, 7],
            normal: [0, 0, 1],
            u_dir: [1, 0, 0],
            v_dir: [0, 1, 0],
            view: StandardView::Top,
        },
        FaceDef {
            idxs: [3, 2, 1, 0],
            normal: [0, 0, -1],
            u_dir: [1, 0, 0],
            v_dir: [0, -1, 0],
            view: StandardView::Bottom,
        },
    ];

    let mut visible_faces = [(0.0_f64, faces[0]); 6];
    let mut visible_count = 0usize;
    for face in faces {
        let normal_f64 = [
            f64::from(face.normal[0]),
            f64::from(face.normal[1]),
            f64::from(face.normal[2]),
        ];
        let facing = dot3(normal_f64, scale3(f, -1.0));
        if facing > 0.05 {
            visible_faces[visible_count] = (facing, face);
            visible_count += 1;
        }
    }
    visible_faces[..visible_count].sort_by(|a, b| b.0.total_cmp(&a.0));

    let quantize_axis = |c: f32| -> i8 {
        if c > VIEWCUBE_EDGE_THRESHOLD {
            1
        } else if c < -VIEWCUBE_EDGE_THRESHOLD {
            -1
        } else {
            0
        }
    };

    let pt = [px, py];
    for &(_, face) in &visible_faces[..visible_count] {
        let quad = [
            pts[face.idxs[0]],
            pts[face.idxs[1]],
            pts[face.idxs[2]],
            pts[face.idxs[3]],
        ];
        if !point_in_convex_quad_2d(pt, &quad) {
            continue;
        }
        let q_center = [
            0.25 * (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]),
            0.25 * (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]),
        ];
        let e_u = [
            0.5 * (quad[1][0] - quad[0][0]),
            0.5 * (quad[1][1] - quad[0][1]),
        ];
        let e_v = [
            0.5 * (quad[3][0] - quad[0][0]),
            0.5 * (quad[3][1] - quad[0][1]),
        ];
        let det = e_u[0] * e_v[1] - e_u[1] * e_v[0];
        let (u_coord, v_coord) = if det.abs() > 1e-6 {
            let dx = pt[0] - q_center[0];
            let dy = pt[1] - q_center[1];
            (
                ((dx * e_v[1] - dy * e_v[0]) / det).clamp(-1.0, 1.0),
                ((e_u[0] * dy - e_u[1] * dx) / det).clamp(-1.0, 1.0),
            )
        } else {
            (0.0, 0.0)
        };

        let du = quantize_axis(u_coord);
        let dv = quantize_axis(v_coord);

        let cell = [
            face.normal[0] + du * face.u_dir[0] + dv * face.v_dir[0],
            face.normal[1] + du * face.u_dir[1] + dv * face.v_dir[1],
            face.normal[2] + du * face.u_dir[2] + dv * face.v_dir[2],
        ];
        let direction = normalize_or(
            [f64::from(cell[0]), f64::from(cell[1]), f64::from(cell[2])],
            [0.0, -1.0, 0.0],
        );
        let (region, hit_face, up) = match (du != 0, dv != 0) {
            (false, false) => {
                let up = match face.view {
                    StandardView::Top => [0.0, 1.0, 0.0],
                    StandardView::Bottom => [0.0, -1.0, 0.0],
                    _ => [0.0, 0.0, 1.0],
                };
                (ViewCubeRegion::Face(face.view), Some(face.view), up)
            }
            (true, true) => (ViewCubeRegion::Corner(cell), None, [0.0, 0.0, 1.0]),
            _ => (ViewCubeRegion::Edge(cell), None, [0.0, 0.0, 1.0]),
        };
        return Some((
            face.view,
            ViewCubeHit {
                region,
                direction,
                up,
                face: hit_face,
            },
        ));
    }
    None
}

/// Hit-tests the top-right ViewCube HUD widget at viewport coordinates `(px, py)` and returns
/// the sub-region (`Face`, `Edge`, or `Corner`) and snap direction/up vectors, or `None` if
/// outside the cube.
///
/// `vp_w`, `vp_h`, `px`, and `py` share the same pixel space: pass logical viewport dimensions and
/// logical pointer coordinates with `dpi_scale = 1.0`, or physical framebuffer dimensions and
/// physical pointer coordinates with `dpi_scale = scale`.
#[must_use]
pub fn hit_test_viewcube_region(
    camera: &OrbitCamera,
    vp_w: u32,
    vp_h: u32,
    px: f32,
    py: f32,
    dpi_scale: f32,
) -> Option<ViewCubeHit> {
    hit_test_viewcube_with_face(camera, vp_w, vp_h, px, py, dpi_scale).map(|(_, hit)| hit)
}

/// Hit-tests the top-right ViewCube HUD widget at viewport coordinates `(px, py)` and returns the
/// [`StandardView`] of the frontmost face under the cursor, or `None` if outside the cube.
///
/// `vp_w`, `vp_h`, `px`, and `py` share the same pixel space: pass logical viewport dimensions and
/// logical pointer coordinates with `dpi_scale = 1.0`, or physical framebuffer dimensions and
/// physical pointer coordinates with `dpi_scale = scale`.
#[must_use]
pub fn hit_test_viewcube(
    camera: &OrbitCamera,
    vp_w: u32,
    vp_h: u32,
    px: f32,
    py: f32,
    dpi_scale: f32,
) -> Option<StandardView> {
    hit_test_viewcube_with_face(camera, vp_w, vp_h, px, py, dpi_scale).map(|(face, _)| face)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_viewcube_point(
        camera: &OrbitCamera,
        vp_w: u32,
        _vp_h: u32,
        dpi_scale: f32,
        pt3: [f64; 3],
    ) -> [f32; 2] {
        let scale = sanitize_hud_scale(dpi_scale);
        let size = VIEWCUBE_SIZE * scale;
        let margin = VIEWCUBE_MARGIN * scale;
        let cx = (vp_w as f32) - margin - size * 0.5;
        let cy = margin + size * 0.5;
        let cube_half = VIEWCUBE_CUBE_HALF_RATIO * size;
        let (s, u, _) = camera.basis();
        [
            cx + (dot3(pt3, s) as f32) * cube_half,
            cy - (dot3(pt3, u) as f32) * cube_half,
        ]
    }

    #[test]
    fn hit_test_viewcube_hits_center_in_isometric_and_misses_outside() {
        let mut cam = OrbitCamera::default();
        cam.snap_view(StandardView::Isometric, None);
        let vp_w = 1280u32;
        let vp_h = 720u32;
        let cx = (vp_w as f32) - VIEWCUBE_MARGIN - VIEWCUBE_SIZE * 0.5;
        let cy = VIEWCUBE_MARGIN + VIEWCUBE_SIZE * 0.5;

        assert!(
            hit_test_viewcube(&cam, vp_w, vp_h, cx, cy, 1.0).is_some(),
            "clicking ViewCube center in isometric view must hit a front-facing face"
        );
        assert_eq!(
            hit_test_viewcube(&cam, vp_w, vp_h, 10.0, 10.0, 1.0),
            None,
            "clicking (10, 10) outside ViewCube must return None"
        );

        cam.snap_view(StandardView::Front, None);
        assert_eq!(
            hit_test_viewcube(&cam, vp_w, vp_h, cx, cy, 1.0),
            Some(StandardView::Front),
            "clicking ViewCube center in Front view must hit StandardView::Front"
        );
    }

    #[test]
    fn hit_test_viewcube_region_distinguishes_face_edge_and_corner_on_isometric_cube()
    -> Result<(), crate::error::ViewError> {
        let mut cam = OrbitCamera::default();
        cam.snap_view(StandardView::Isometric, None);
        let vp_w = 1280u32;
        let vp_h = 720u32;

        // Top face center (u=0, v=0 on z=+1 face).
        let top_center = project_viewcube_point(&cam, vp_w, vp_h, 1.0, [0.0, 0.0, 1.0]);
        let top_hit = hit_test_viewcube_region(&cam, vp_w, vp_h, top_center[0], top_center[1], 1.0)
            .ok_or(crate::error::ViewError::EmptyScene)?;
        assert_eq!(top_hit.region, ViewCubeRegion::Face(StandardView::Top));
        assert_eq!(top_hit.face, Some(StandardView::Top));
        assert!(norm3(sub3(top_hit.direction, [0.0, 0.0, 1.0])) < 1e-12);
        assert!(norm3(sub3(top_hit.up, [0.0, 1.0, 0.0])) < 1e-12);

        // Front face center (u=0, v=0 on y=-1 face) and Right face center (x=+1 face).
        let front_center = project_viewcube_point(&cam, vp_w, vp_h, 1.0, [0.0, -1.0, 0.0]);
        let front_hit =
            hit_test_viewcube_region(&cam, vp_w, vp_h, front_center[0], front_center[1], 1.0)
                .ok_or(crate::error::ViewError::EmptyScene)?;
        assert_eq!(front_hit.region, ViewCubeRegion::Face(StandardView::Front));
        assert_eq!(front_hit.face, Some(StandardView::Front));

        let right_center = project_viewcube_point(&cam, vp_w, vp_h, 1.0, [1.0, 0.0, 0.0]);
        let right_hit =
            hit_test_viewcube_region(&cam, vp_w, vp_h, right_center[0], right_center[1], 1.0)
                .ok_or(crate::error::ViewError::EmptyScene)?;
        assert_eq!(right_hit.region, ViewCubeRegion::Face(StandardView::Right));
        assert_eq!(right_hit.face, Some(StandardView::Right));

        // Front-Top edge (u=0, v=-0.85 on Top face -> cell [0, -1, 1]).
        let edge_pt = project_viewcube_point(&cam, vp_w, vp_h, 1.0, [0.0, -0.85, 1.0]);
        let edge_hit = hit_test_viewcube_region(&cam, vp_w, vp_h, edge_pt[0], edge_pt[1], 1.0)
            .ok_or(crate::error::ViewError::EmptyScene)?;
        assert_eq!(edge_hit.region, ViewCubeRegion::Edge([0, -1, 1]));
        assert_eq!(edge_hit.face, None);
        let exp_edge_dir = normalize_or([0.0, -1.0, 1.0], [0.0; 3]);
        assert!(norm3(sub3(edge_hit.direction, exp_edge_dir)) < 1e-12);
        assert!(norm3(sub3(edge_hit.up, [0.0, 0.0, 1.0])) < 1e-12);

        // Front-Right-Top corner (u=0.85, v=-0.85 on Top face -> cell [1, -1, 1]).
        let corner_pt = project_viewcube_point(&cam, vp_w, vp_h, 1.0, [0.85, -0.85, 1.0]);
        let corner_hit =
            hit_test_viewcube_region(&cam, vp_w, vp_h, corner_pt[0], corner_pt[1], 1.0)
                .ok_or(crate::error::ViewError::EmptyScene)?;
        assert_eq!(corner_hit.region, ViewCubeRegion::Corner([1, -1, 1]));
        assert_eq!(corner_hit.face, None);
        let exp_corner_dir = normalize_or([1.0, -1.0, 1.0], [0.0; 3]);
        assert!(norm3(sub3(corner_hit.direction, exp_corner_dir)) < 1e-12);
        assert!(norm3(sub3(corner_hit.up, [0.0, 0.0, 1.0])) < 1e-12);

        // Outside cube returns None.
        assert_eq!(
            hit_test_viewcube_region(&cam, vp_w, vp_h, 10.0, 10.0, 1.0),
            None
        );
        Ok(())
    }

    #[test]
    fn viewcube_hovered_draws_halo_ring_pixels_in_cpu_render() -> Result<(), crate::error::ViewError>
    {
        let mut scene = CadScene::new();
        scene.show_grid = false;
        scene.show_triad = false;
        scene.show_viewcube = true;
        scene.viewcube_hovered = false;
        let cfg = crate::raster::RenderConfig {
            width: 240,
            height: 180,
            supersample: 1,
            dpi_scale: 1.0,
        };
        let base = crate::raster::render_scene(&scene, None, &cfg)?;

        scene.viewcube_hovered = true;
        let hovered = crate::raster::render_scene(&scene, None, &cfg)?;
        assert_ne!(base.rgba, hovered.rgba);

        // Count cyan hover pixels inside the ViewCube 76x76 box (x in 152..228, y in 12..88).
        let count_hover_cyan = |rgba: &[u8]| -> usize {
            let mut count = 0usize;
            for py in 12usize..88 {
                for px in 152usize..228 {
                    let idx = (py * 240 + px) * 4;
                    let r = rgba[idx];
                    let b = rgba[idx + 2];
                    if b > r.saturating_add(50) {
                        count += 1;
                    }
                }
            }
            count
        };
        assert!(count_hover_cyan(&hovered.rgba) > count_hover_cyan(&base.rgba) + 40);
        Ok(())
    }
}
