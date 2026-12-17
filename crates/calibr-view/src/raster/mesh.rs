//! Scene triangle rasterization, PBR/FEA shading, and section cap rendering.

use crate::camera::{
    ProjectionMode, add3, cross3, dot3, mul_mat4_f64, mul_mat4_vec4, norm3, normalize_or,
    orthonormal_basis, scale3, sub3,
};
use crate::error::ViewError;
use crate::overlay::OverlayScene;
use crate::pbr::{PbrBsdfParams, aces_tonemap, apply_screen_space_ao, eval_cook_torrance_pbr_ext};
use crate::scene::{
    CadScene, DiffHighlight, DiffTag, FeaPlotMode, SceneBody, ShadingMode, eval_fea_scalar_srgb,
};
use crate::section::{
    SectionPlane, clip_triangle_against_planes_with_scalars, collect_section_scalar_samples,
    compute_section_cap_segments, sample_section_scalar_idw,
};
use crate::theme::{ThemeMode, ThemePalette, rgba_hex, srgb_to_linear};

use super::drawing::render_drawing_sheet_frame_into;
use super::framebuffer::{
    ClipVert, CpuRasterScratch, DepthTestMode, EdgeDrawOpts, FrameBuffer, NearClippedTri,
    RenderConfig, RenderedFrame, ShadeContext, clamp_inclusive_pixel_bounds,
};
use super::overlays::{
    draw_3d_clipped_edge, draw_body_edges, draw_body_occluded_edges, draw_corner_triad_scaled,
    draw_overlay_scene, draw_scalar_colorbar, draw_viewcube_scaled, rasterize_ground_grid,
};

/// Renders `scene` and optional 2D `overlay` into a deterministic [`RenderedFrame`].
pub fn render_scene(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    config: &RenderConfig,
) -> Result<RenderedFrame, ViewError> {
    let mut scratch = CpuRasterScratch::new();
    let mut rgba = Vec::new();
    render_scene_rgba8_into(scene, overlay, config, &mut scratch, &mut rgba)?;
    Ok(RenderedFrame {
        width: config.width,
        height: config.height,
        rgba,
    })
}

/// Renders `scene` and optional 2D `overlay` into tightly packed RGBA8 bytes in `out`,
/// reusing `scratch` and `out` buffer capacities across frames.
pub fn render_scene_rgba8_into(
    scene: &CadScene,
    overlay: Option<&OverlayScene>,
    config: &RenderConfig,
    scratch: &mut CpuRasterScratch,
    out: &mut Vec<u8>,
) -> Result<(), ViewError> {
    config.validate()?;
    scene.camera.validate()?;

    if let Some(sheet) = &scene.drawing_sheet {
        render_drawing_sheet_frame_into(sheet, config, &mut scratch.fb, out);
        return Ok(());
    }

    let palette = ThemePalette::for_mode(scene.theme);
    let CpuRasterScratch {
        fb,
        active_planes,
        all_cap_segments,
        other_planes,
        near_tris,
        clip_poly,
        clip_out,
        tri_curv,
        segs_2d,
    } = scratch;

    fb.reset_for_palette(config.width, config.height, config.supersample, &palette);
    let aspect = (config.width as f64) / (config.height as f64);
    let (_, _, cam_forward) = scene.camera.basis();
    let vp = mul_mat4_f64(
        &scene.camera.proj_matrix_f64(aspect),
        &scene.camera.view_matrix_f64(),
    );

    let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
    let fill_dir = normalize_or([-0.60, 0.50, 0.35], [0.0, 0.0, 1.0]);
    let rim_dir = normalize_or([-0.20, 0.80, 0.40], [0.0, 0.0, 1.0]);
    let pull_dir = normalize_or(scene.effective_pull_direction(), [0.0, 0.0, 1.0]);
    let zebra_axis = normalize_or([0.28, 0.48, 0.83], [0.0, 0.0, 1.0]);
    let hidden_line_lin = srgb_to_linear([
        palette.hidden_line_fill[0],
        palette.hidden_line_fill[1],
        palette.hidden_line_fill[2],
    ]);
    let select_lin = srgb_to_linear([palette.select[0], palette.select[1], palette.select[2]]);
    let hover_lin = srgb_to_linear([palette.hover[0], palette.hover[1], palette.hover[2]]);
    let draft_core_lin = srgb_to_linear([0.14, 0.72, 0.36]);
    let draft_cavity_lin = srgb_to_linear([0.18, 0.48, 0.88]);
    let draft_marginal_lin = srgb_to_linear([0.95, 0.76, 0.12]);
    let amb_base = match scene.theme {
        ThemeMode::Dark => 0.24,
        ThemeMode::Light => 0.32,
    };

    active_planes.clear();
    for plane in &scene.section.planes {
        if plane.enabled
            && plane.origin.iter().all(|v| v.is_finite())
            && plane.normal.iter().all(|v| v.is_finite())
            && norm3(plane.normal) > 1e-12
        {
            active_planes.push(*plane);
            if active_planes.len() == 6 {
                break;
            }
        }
    }

    // 1. Opaque and translucent solid shading passes.
    if scene.shading != ShadingMode::Wireframe {
        for pass_translucent in [false, true] {
            for body in scene.bodies.values() {
                if !body.visible {
                    continue;
                }
                let is_translucent = body_is_translucent(scene, body);
                if is_translucent != pass_translucent {
                    continue;
                }
                let body_planes: &[SectionPlane] =
                    if body.is_fastener && scene.section.exclude_fasteners {
                        &[]
                    } else {
                        active_planes.as_slice()
                    };
                let albedo_lin = srgb_to_linear(body.material.base_rgb);
                let rough = body.material.roughness.clamp(0.08, 0.96);
                let metal = body.material.metallic.clamp(0.0, 1.0);
                let diffuse_tint_lin = [
                    albedo_lin[0] * (1.0 - 0.55 * metal),
                    albedo_lin[1] * (1.0 - 0.55 * metal),
                    albedo_lin[2] * (1.0 - 0.55 * metal),
                ];
                let f0_matte = [
                    0.04 * (1.0 - metal) + albedo_lin[0] * metal,
                    0.04 * (1.0 - metal) + albedo_lin[1] * metal,
                    0.04 * (1.0 - metal) + albedo_lin[2] * metal,
                ];
                let diff_tint_lin = match body.diff_tag {
                    DiffTag::Unchanged => None,
                    DiffTag::Added => Some(srgb_to_linear([
                        palette.diff_added[0],
                        palette.diff_added[1],
                        palette.diff_added[2],
                    ])),
                    DiffTag::Removed => Some(srgb_to_linear([
                        palette.diff_removed[0],
                        palette.diff_removed[1],
                        palette.diff_removed[2],
                    ])),
                    DiffTag::Modified => Some(srgb_to_linear([
                        palette.diff_modified[0],
                        palette.diff_modified[1],
                        palette.diff_modified[2],
                    ])),
                };
                let diff_highlight_lin = match body.diff_highlight {
                    DiffHighlight::None => None,
                    DiffHighlight::Added => Some(srgb_to_linear([0.18_f32, 0.82, 0.45])),
                    DiffHighlight::Removed => Some(srgb_to_linear([0.92_f32, 0.25, 0.25])),
                };

                let ctx = ShadeContext {
                    scene,
                    body,
                    vp,
                    eye: scene.camera.eye,
                    cam_forward,
                    key_dir,
                    fill_dir,
                    rim_dir,
                    pull_dir,
                    zebra_axis,
                    hidden_line_lin,
                    select_lin,
                    hover_lin,
                    albedo_lin,
                    diffuse_tint_lin,
                    f0_matte,
                    amb_base,
                    spec_pow_broad: ((1.0 - rough) * 48.0 + 4.0).max(2.0),
                    spec_pow_tight: ((1.0 - rough) * 140.0 + 14.0).max(6.0),
                    spec_weight_broad: 0.28 * (1.0 - 0.5 * rough),
                    spec_weight_tight: 0.35 * (1.0 - rough),
                    diff_tint_lin,
                    diff_highlight_lin,
                    draft_core_lin,
                    draft_cavity_lin,
                    draft_marginal_lin,
                    pbr_params: PbrBsdfParams {
                        metallic: body.material.metallic,
                        roughness: body.material.roughness,
                        ior: body.material.ior,
                        transmission: body.material.transmission,
                        clearcoat: body.material.clearcoat,
                        clearcoat_roughness: body.material.clearcoat_roughness,
                        anisotropy: body.material.anisotropy,
                    },
                };
                rasterize_body_triangles(
                    &ctx,
                    body_planes,
                    is_translucent,
                    near_tris,
                    clip_poly,
                    clip_out,
                    tri_curv,
                    fb,
                );
            }
        }
        if scene.enable_ssao || scene.shading == ShadingMode::RealisticPbr {
            let ssao_radius = 3usize * usize::from(config.supersample.max(1));
            apply_screen_space_ao(&mut fb.color, &fb.depth, fb.sw, fb.sh, ssao_radius, 0.35);
        }
    }

    // 2. Solid hatched section caps + cut boundary outlines.
    all_cap_segments.clear();
    if !active_planes.is_empty() && scene.shading != ShadingMode::Wireframe {
        for body in scene.bodies.values() {
            if !body.visible || (body.is_fastener && scene.section.exclude_fasteners) {
                continue;
            }
            for (p_idx, plane) in active_planes.iter().enumerate() {
                let segs = compute_section_cap_segments(&body.mesh, plane);
                if segs.is_empty() {
                    continue;
                }
                if scene.section.show_caps {
                    rasterize_section_cap(
                        scene,
                        body,
                        &palette,
                        plane,
                        active_planes,
                        p_idx,
                        &segs,
                        segs_2d,
                        &vp,
                        aspect,
                        fb,
                    );
                }
                for (a, b) in segs {
                    all_cap_segments.push((p_idx, a, b));
                }
            }
        }
    }

    // 3. Depth-tested infinite metric reference grid + optional ground-plane shadow.
    if scene.show_grid || scene.enable_ground_shadow || scene.shading == ShadingMode::RealisticPbr {
        rasterize_ground_grid(scene, &palette, aspect, key_dir, fb);
    }

    // 4. Crisp anti-aliased depth-biased B-Rep edges, hidden-line occluded dashes, free
    //    boundary edges, and dark section cap outlines.
    let depth_mode = if scene.shading == ShadingMode::Wireframe {
        DepthTestMode::None
    } else {
        DepthTestMode::VisibleOnly
    };
    if scene.shading == ShadingMode::HiddenLine {
        for body in scene.bodies.values() {
            if !body.visible {
                continue;
            }
            let body_planes: &[SectionPlane] =
                if body.is_fastener && scene.section.exclude_fasteners {
                    &[]
                } else {
                    active_planes.as_slice()
                };
            draw_body_occluded_edges(scene, &palette, body, body_planes, &vp, fb);
        }
    }
    for body in scene.bodies.values() {
        if !body.visible {
            continue;
        }
        let body_planes: &[SectionPlane] = if body.is_fastener && scene.section.exclude_fasteners {
            &[]
        } else {
            active_planes.as_slice()
        };
        draw_body_edges(scene, &palette, body, body_planes, &vp, depth_mode, fb);
    }
    let cap_outline_col = if scene.section.show_caps {
        rgba_hex(0x111827, 255)
    } else {
        palette.cut
    };
    let mut cached_p_idx = usize::MAX;
    for &(p_idx, a, b) in all_cap_segments.iter() {
        if p_idx != cached_p_idx {
            other_planes.clear();
            for (idx, &pl) in active_planes.iter().enumerate() {
                if idx != p_idx {
                    other_planes.push(pl);
                }
            }
            cached_p_idx = p_idx;
        }
        let _ = draw_3d_clipped_edge(
            &a,
            &b,
            other_planes,
            &vp,
            EdgeDrawOpts {
                color: cap_outline_col,
                width: 1.5,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 2.5e-4,
                depth_mode,
            },
            fb,
        );
    }

    if !scene.overlay_meshes.is_empty() {
        rasterize_overlay_meshes(
            scene,
            active_planes,
            &vp,
            scene.camera.eye,
            key_dir,
            fill_dir,
            rim_dir,
            near_tris,
            clip_poly,
            clip_out,
            fb,
        );
    }

    for seg in &scene.overlays {
        let _ = draw_3d_clipped_edge(
            &seg.start,
            &seg.end,
            &[],
            &vp,
            EdgeDrawOpts {
                color: seg.color,
                width: 0.9,
                dashed: false,
                dash_offset_px: 0.0,
                depth_bias: 1.8e-4,
                depth_mode,
            },
            fb,
        );
    }

    let dpi_scale = config.effective_dpi_scale();

    // 5. Retained 2D overlay primitives.
    if let Some(ov) = overlay {
        draw_overlay_scene(ov, scene.theme, dpi_scale, fb);
    }

    // 6. Screen-space corner orientation triad (bottom-left), 76x76 ViewCube (top-right),
    //    and optional FEA scalar colorbar legend.
    if scene.show_triad {
        draw_corner_triad_scaled(scene, dpi_scale, fb);
    }
    if scene.show_viewcube {
        draw_viewcube_scaled(scene, dpi_scale, fb);
    }
    if let Some(legend) = &scene.scalar_legend {
        draw_scalar_colorbar(
            legend,
            &scene.fea_post,
            scene.theme,
            scene.show_viewcube,
            dpi_scale,
            fb,
        );
    }

    fb.downsample_into(out);
    Ok(())
}

#[inline]
fn body_is_translucent(scene: &CadScene, body: &SceneBody) -> bool {
    let is_selected_xray = scene.selection.xray_selected
        && (scene.selection.selected_bodies.contains(&body.id)
            || scene
                .selection
                .selected_faces
                .iter()
                .any(|&(bid, _)| bid == body.id));
    let transmissive_pbr = scene.shading == ShadingMode::RealisticPbr
        && body.material.transmission > 0.01
        && body.material.metallic < 0.99;
    body.material.opacity < 0.99
        || transmissive_pbr
        || body.diff_tag == DiffTag::Removed
        || body.diff_highlight != DiffHighlight::None
        || is_selected_xray
}

fn compute_vertex_curvature_proxy_into(body: &SceneBody, tri_curv: &mut Vec<f32>) {
    let n_verts = body.mesh.welded_positions.len();
    let mut normal_sum = vec![[0.0_f64; 3]; n_verts];
    let mut counts = vec![0usize; n_verts];

    for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
        let Some(&ns) = body.mesh.face_normals.get(tri_idx) else {
            continue;
        };
        for (vi, n) in [ia, ib, ic].into_iter().zip(ns) {
            if let (Some(nsum), Some(cnt)) = (normal_sum.get_mut(vi), counts.get_mut(vi)) {
                *nsum = add3(*nsum, n);
                *cnt += 1;
            }
        }
    }

    let mut avg_n = vec![[0.0_f64, 0.0, 1.0]; n_verts];
    for ((avg, &sum), &cnt) in avg_n.iter_mut().zip(normal_sum.iter()).zip(counts.iter()) {
        if cnt > 0 {
            *avg = normalize_or(sum, [0.0, 0.0, 1.0]);
        }
    }

    tri_curv.clear();
    tri_curv.resize(body.mesh.welded_triangles.len(), 0.0_f32);
    for (tri_idx, &[ia, ib, ic]) in body.mesh.welded_triangles.iter().enumerate() {
        let (Some(&ns), Some(&pa), Some(&pb), Some(&pc), Some(&na), Some(&nb), Some(&nc)) = (
            body.mesh.face_normals.get(tri_idx),
            body.mesh.welded_positions.get(ia),
            body.mesh.welded_positions.get(ib),
            body.mesh.welded_positions.get(ic),
            avg_n.get(ia),
            avg_n.get(ib),
            avg_n.get(ic),
        ) else {
            continue;
        };
        let perim = (norm3(sub3(pb, pa)) + norm3(sub3(pc, pb)) + norm3(sub3(pa, pc))).max(1e-6);
        let d_n = norm3(sub3(ns[1], ns[0])) + norm3(sub3(ns[2], ns[1])) + norm3(sub3(ns[0], ns[2]));
        let d_avg = norm3(sub3(nb, na)) + norm3(sub3(nc, nb)) + norm3(sub3(na, nc));
        tri_curv[tri_idx] = ((d_n.max(0.5 * d_avg) * 3.0) / perim) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_body_triangles(
    ctx: &ShadeContext<'_>,
    planes: &[SectionPlane],
    translucent: bool,
    near_tris: &mut Vec<NearClippedTri>,
    clip_poly: &mut Vec<ClipVert>,
    clip_out: &mut Vec<ClipVert>,
    tri_curv: &mut Vec<f32>,
    fb: &mut FrameBuffer,
) {
    if ctx.scene.shading == ShadingMode::Curvature {
        compute_vertex_curvature_proxy_into(ctx.body, tri_curv);
    } else {
        tri_curv.clear();
    }

    let scalars = ctx.body.vertex_scalars.as_deref();
    let cull_backfaces = !translucent
        && !ctx.body.is_open_surface
        && planes.is_empty()
        && !(ctx.scene.fea_post.iso_clip_enabled && scalars.is_some());
    let is_perspective = ctx.scene.camera.projection == ProjectionMode::Perspective;

    for (tri_idx, &[ia, ib, ic]) in ctx.body.mesh.welded_triangles.iter().enumerate() {
        let (Some(&pa), Some(&pb), Some(&pc), Some(&nrm), Some(&face_id)) = (
            ctx.body.mesh.welded_positions.get(ia),
            ctx.body.mesh.welded_positions.get(ib),
            ctx.body.mesh.welded_positions.get(ic),
            ctx.body.mesh.face_normals.get(tri_idx),
            ctx.body.mesh.triangle_faces.get(tri_idx),
        ) else {
            continue;
        };
        let tri = [pa, pb, pc];
        let curv = tri_curv.get(tri_idx).copied().unwrap_or(0.0);
        let tri_s = scalars.map_or([0.0_f32; 3], |arr| {
            [
                arr.get(ia).copied().unwrap_or(0.0),
                arr.get(ib).copied().unwrap_or(0.0),
                arr.get(ic).copied().unwrap_or(0.0),
            ]
        });

        if ctx.scene.fea_post.iso_clip_enabled && scalars.is_some() {
            let avg_s = (f64::from(tri_s[0]) + f64::from(tri_s[1]) + f64::from(tri_s[2])) / 3.0;
            if avg_s < ctx.scene.fea_post.iso_clip_min || avg_s > ctx.scene.fea_post.iso_clip_max {
                continue;
            }
        }

        if planes.is_empty() {
            if cull_backfaces {
                let geo_n = cross3(sub3(pb, pa), sub3(pc, pa));
                let backfacing = if is_perspective {
                    dot3(geo_n, sub3(ctx.eye, pa)) <= 0.0
                } else {
                    dot3(geo_n, ctx.cam_forward) >= 0.0
                };
                if backfacing {
                    continue;
                }
            }
            clip_tri_near_plane_into(tri, nrm, tri_s, &ctx.vp, clip_poly, clip_out, near_tris);
            for clipped in near_tris.iter() {
                rasterize_screen_tri(ctx, face_id, curv, translucent, cull_backfaces, clipped, fb);
            }
        } else {
            for (s_tri, s_nrm, s_scalars) in
                clip_triangle_against_planes_with_scalars(tri, nrm, tri_s, planes)
            {
                clip_tri_near_plane_into(
                    s_tri, s_nrm, s_scalars, &ctx.vp, clip_poly, clip_out, near_tris,
                );
                for clipped in near_tris.iter() {
                    rasterize_screen_tri(ctx, face_id, curv, translucent, false, clipped, fb);
                }
            }
        }
    }
}

fn clip_tri_near_plane_into(
    tri: [[f64; 3]; 3],
    nrm: [[f64; 3]; 3],
    scalars: [f32; 3],
    vp: &[[f64; 4]; 4],
    poly: &mut Vec<ClipVert>,
    out: &mut Vec<ClipVert>,
    tris: &mut Vec<NearClippedTri>,
) {
    tris.clear();
    poly.clear();
    poly.push(ClipVert {
        p: tri[0],
        n: nrm[0],
        s: scalars[0],
        clip: mul_mat4_vec4(vp, [tri[0][0], tri[0][1], tri[0][2], 1.0]),
    });
    poly.push(ClipVert {
        p: tri[1],
        n: nrm[1],
        s: scalars[1],
        clip: mul_mat4_vec4(vp, [tri[1][0], tri[1][1], tri[1][2], 1.0]),
    });
    poly.push(ClipVert {
        p: tri[2],
        n: nrm[2],
        s: scalars[2],
        clip: mul_mat4_vec4(vp, [tri[2][0], tri[2][1], tri[2][2], 1.0]),
    });

    // Clip successively against w_clip >= 1e-5 and z_clip >= 0.0.
    for pass in 0..2 {
        let len = poly.len();
        if len < 3 {
            return;
        }
        out.clear();
        for i in 0..len {
            let a = poly[i];
            let b = poly[(i + 1) % len];
            let (da, db) = if pass == 0 {
                (a.clip[3] - 1e-5, b.clip[3] - 1e-5)
            } else {
                (a.clip[2], b.clip[2])
            };
            let a_in = da >= 0.0;
            let b_in = db >= 0.0;
            match (a_in, b_in) {
                (true, true) => out.push(b),
                (true, false) => {
                    let denom = da - db;
                    if denom.abs() > 1e-15 {
                        let t = (da / denom).clamp(0.0, 1.0);
                        out.push(lerp_clip_vert(a, b, t));
                    }
                }
                (false, true) => {
                    let denom = da - db;
                    if denom.abs() > 1e-15 {
                        let t = (da / denom).clamp(0.0, 1.0);
                        out.push(lerp_clip_vert(a, b, t));
                    }
                    out.push(b);
                }
                (false, false) => {}
            }
        }
        std::mem::swap(poly, out);
    }
    if poly.len() < 3 {
        return;
    }

    let v0 = poly[0];
    for i in 1..(poly.len() - 1) {
        let v1 = poly[i];
        let v2 = poly[i + 1];
        tris.push(NearClippedTri {
            p: [v0.p, v1.p, v2.p],
            n: [v0.n, v1.n, v2.n],
            s: [v0.s, v1.s, v2.s],
            clip: [v0.clip, v1.clip, v2.clip],
        });
    }
}

#[inline]
fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f64) -> ClipVert {
    let p = add3(a.p, scale3(sub3(b.p, a.p), t));
    let n = normalize_or(add3(scale3(a.n, 1.0 - t), scale3(b.n, t)), a.n);
    let s = a.s + (t as f32) * (b.s - a.s);
    let clip = [
        a.clip[0] + t * (b.clip[0] - a.clip[0]),
        a.clip[1] + t * (b.clip[1] - a.clip[1]),
        a.clip[2] + t * (b.clip[2] - a.clip[2]),
        a.clip[3] + t * (b.clip[3] - a.clip[3]),
    ];
    ClipVert { p, n, s, clip }
}

fn rasterize_screen_tri(
    ctx: &ShadeContext<'_>,
    face_id: cadr::brep::FaceId,
    curv: f32,
    translucent: bool,
    cull_backfaces: bool,
    tri: &NearClippedTri,
    fb: &mut FrameBuffer,
) {
    let p3 = tri.p;
    let n3 = tri.n;
    let clip3 = tri.clip;
    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;

    let inv_w = [1.0 / clip3[0][3], 1.0 / clip3[1][3], 1.0 / clip3[2][3]];
    let scr = [
        [
            (clip3[0][0] * inv_w[0] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[0][1] * inv_w[0]) * 0.5 * sh_f,
            clip3[0][2] * inv_w[0],
        ],
        [
            (clip3[1][0] * inv_w[1] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[1][1] * inv_w[1]) * 0.5 * sh_f,
            clip3[1][2] * inv_w[1],
        ],
        [
            (clip3[2][0] * inv_w[2] + 1.0) * 0.5 * sw_f,
            (1.0 - clip3[2][1] * inv_w[2]) * 0.5 * sh_f,
            clip3[2][2] * inv_w[2],
        ],
    ];

    let area = edge_fn_2d(scr[0], scr[1], scr[2]);
    if cull_backfaces {
        if area >= -1e-8 {
            return;
        }
    } else if area.abs() <= 1e-8 {
        return;
    }

    let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(
        scr[0][0].min(scr[1][0]).min(scr[2][0]).floor() as f32,
        scr[0][0].max(scr[1][0]).max(scr[2][0]).ceil() as f32,
        fb.sw,
    ) else {
        return;
    };
    let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(
        scr[0][1].min(scr[1][1]).min(scr[2][1]).floor() as f32,
        scr[0][1].max(scr[1][1]).max(scr[2][1]).ceil() as f32,
        fb.sh,
    ) else {
        return;
    };

    let inv_area = 1.0 / area;

    let is_hovered = (ctx.scene.hover.body_id == Some(ctx.body.id)
        && (ctx.scene.hover.face_id.is_none() || ctx.scene.hover.face_id == Some(face_id)))
        || ctx
            .scene
            .selection
            .hovered_faces
            .contains(&(ctx.body.id, face_id));
    let is_selected = ctx.scene.selection.selected_bodies.contains(&ctx.body.id)
        || ctx
            .scene
            .selection
            .selected_faces
            .contains(&(ctx.body.id, face_id));
    let sel_lin = is_selected.then_some(ctx.select_lin);
    let hov_lin = (!is_selected && is_hovered).then_some(ctx.hover_lin);

    for py in min_y..=max_y {
        let fy = (py as f64) + 0.5;
        for px in min_x..=max_x {
            let fx = (px as f64) + 0.5;
            let pt = [fx, fy, 0.0];
            let w0 = edge_fn_2d(scr[1], scr[2], pt) * inv_area;
            let w1 = edge_fn_2d(scr[2], scr[0], pt) * inv_area;
            let w2 = edge_fn_2d(scr[0], scr[1], pt) * inv_area;
            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }

            let z_ndc = (w0 * scr[0][2] + w1 * scr[1][2] + w2 * scr[2][2]) as f32;
            if !(0.0..=1.0).contains(&z_ndc) {
                continue;
            }
            let idx = py * fb.sw + px;
            if z_ndc >= fb.depth[idx] {
                continue;
            }

            // Perspective-correct attribute interpolation.
            let denom = (w0 * inv_w[0] + w1 * inv_w[1] + w2 * inv_w[2]).max(1e-18);
            let b0 = (w0 * inv_w[0]) / denom;
            let b1 = (w1 * inv_w[1]) / denom;
            let b2 = (w2 * inv_w[2]) / denom;

            let world_p = add3(
                add3(scale3(p3[0], b0), scale3(p3[1], b1)),
                scale3(p3[2], b2),
            );
            let mut n = normalize_or(
                add3(
                    add3(scale3(n3[0], b0), scale3(n3[1], b1)),
                    scale3(n3[2], b2),
                ),
                [0.0, 0.0, 1.0],
            );
            let view_dir = normalize_or(sub3(ctx.eye, world_p), [0.0, -1.0, 1.0]);
            if ctx.scene.shading != ShadingMode::DraftAngle && dot3(n, view_dir) < 0.0 {
                n = scale3(n, -1.0);
            }

            let mut lit = if ctx.body.vertex_scalars.is_some()
                && (ctx.scene.scalar_legend.is_some()
                    || ctx.scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety)
            {
                let scalar_val =
                    (b0 as f32) * tri.s[0] + (b1 as f32) * tri.s[1] + (b2 as f32) * tri.s[2];
                let srgb = eval_fea_scalar_srgb(
                    scalar_val,
                    &ctx.scene.fea_post,
                    ctx.scene.scalar_legend.as_ref(),
                );
                let base_lin = srgb_to_linear(srgb);
                let ndotl = dot3(n, ctx.key_dir).max(0.0) as f32;
                let fill = dot3(n, ctx.fill_dir).max(0.0) as f32;
                let hemi = (0.5 + 0.5 * n[2]) as f32;
                let shade = (0.46 + 0.42 * ndotl + 0.14 * fill + 0.14 * hemi).clamp(0.38, 1.12);
                [
                    base_lin[0] * shade,
                    base_lin[1] * shade,
                    base_lin[2] * shade,
                ]
            } else {
                shade_fragment(ctx, n, view_dir, curv)
            };

            // Apply diff tag, ghost-diff highlight, and hover/select tints in linear space.
            if ctx.scene.shading != ShadingMode::HiddenLine {
                if let Some(tint) = ctx.diff_tint_lin {
                    lit = mix_rgb(lit, tint, 0.48);
                }
                if let Some(hl) = ctx.diff_highlight_lin {
                    lit = mix_rgb(lit, hl, 0.65);
                }
                if let Some(sel) = sel_lin {
                    lit = mix_rgb(lit, sel, 0.36);
                } else if let Some(hov) = hov_lin {
                    lit = mix_rgb(lit, hov, 0.24);
                }
            }

            if translucent {
                let alpha = match ctx.body.diff_highlight {
                    DiffHighlight::Added => 0.42,
                    DiffHighlight::Removed => 0.35,
                    DiffHighlight::None => {
                        if ctx.body.diff_tag == DiffTag::Removed {
                            0.42
                        } else if ctx.body.material.opacity < 0.99 {
                            ctx.body.material.opacity
                        } else if ctx.scene.shading == ShadingMode::RealisticPbr
                            && ctx.body.material.transmission > 0.01
                            && ctx.body.material.metallic < 0.99
                        {
                            let trans_eff = (1.0 - ctx.body.material.metallic.clamp(0.0, 1.0))
                                * ctx.body.material.transmission.clamp(0.0, 1.0);
                            let eta = if ctx.body.material.ior > 1.0 {
                                ctx.body.material.ior
                            } else {
                                1.5
                            };
                            let r0 = (eta - 1.0) / (eta + 1.0);
                            let f0_d = r0 * r0;
                            let ndv = dot3(n, view_dir).clamp(0.0, 1.0) as f32;
                            let x = 1.0 - ndv;
                            let x2 = x * x;
                            let fresnel_v = f0_d + (1.0 - f0_d) * (x2 * x2 * x);
                            (1.0 - trans_eff * (1.0 - fresnel_v.max(0.14))).clamp(0.14, 1.0)
                        } else {
                            0.34
                        }
                    }
                };
                fb.blend_pixel(px, py, lit, alpha);
            } else {
                fb.write_opaque_pixel(px, py, z_ndc, lit);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_overlay_meshes(
    scene: &CadScene,
    planes: &[SectionPlane],
    vp: &[[f64; 4]; 4],
    eye: [f64; 3],
    key_dir: [f64; 3],
    fill_dir: [f64; 3],
    rim_dir: [f64; 3],
    near_tris: &mut Vec<NearClippedTri>,
    clip_poly: &mut Vec<ClipVert>,
    clip_out: &mut Vec<ClipVert>,
    fb: &mut FrameBuffer,
) {
    for pass_translucent in [false, true] {
        for mesh in &scene.overlay_meshes {
            let alpha = mesh.color[3].clamp(0.0, 1.0);
            let is_translucent = alpha < 0.99;
            if is_translucent != pass_translucent {
                continue;
            }
            let n_len = mesh.positions.len().min(mesh.normals.len());
            if n_len == 0 || mesh.indices.is_empty() {
                continue;
            }
            let albedo = srgb_to_linear([mesh.color[0], mesh.color[1], mesh.color[2]]);
            for &[ia, ib, ic] in &mesh.indices {
                let (Some(&pa), Some(&pb), Some(&pc), Some(&na), Some(&nb), Some(&nc)) = (
                    mesh.positions.get(ia as usize),
                    mesh.positions.get(ib as usize),
                    mesh.positions.get(ic as usize),
                    mesh.normals.get(ia as usize),
                    mesh.normals.get(ib as usize),
                    mesh.normals.get(ic as usize),
                ) else {
                    continue;
                };
                let nrm = [
                    [f64::from(na[0]), f64::from(na[1]), f64::from(na[2])],
                    [f64::from(nb[0]), f64::from(nb[1]), f64::from(nb[2])],
                    [f64::from(nc[0]), f64::from(nc[1]), f64::from(nc[2])],
                ];
                if planes.is_empty() {
                    clip_tri_near_plane_into(
                        [pa, pb, pc],
                        nrm,
                        [0.0; 3],
                        vp,
                        clip_poly,
                        clip_out,
                        near_tris,
                    );
                    rasterize_clipped_overlay_tris(
                        near_tris,
                        albedo,
                        alpha,
                        is_translucent,
                        eye,
                        key_dir,
                        fill_dir,
                        rim_dir,
                        fb,
                    );
                } else {
                    for (s_tri, s_nrm, _) in clip_triangle_against_planes_with_scalars(
                        [pa, pb, pc],
                        nrm,
                        [0.0; 3],
                        planes,
                    ) {
                        clip_tri_near_plane_into(
                            s_tri, s_nrm, [0.0; 3], vp, clip_poly, clip_out, near_tris,
                        );
                        rasterize_clipped_overlay_tris(
                            near_tris,
                            albedo,
                            alpha,
                            is_translucent,
                            eye,
                            key_dir,
                            fill_dir,
                            rim_dir,
                            fb,
                        );
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_clipped_overlay_tris(
    near_tris: &[NearClippedTri],
    albedo: [f32; 3],
    alpha: f32,
    is_translucent: bool,
    eye: [f64; 3],
    key_dir: [f64; 3],
    fill_dir: [f64; 3],
    rim_dir: [f64; 3],
    fb: &mut FrameBuffer,
) {
    let sw_f = fb.sw as f64;
    let sh_f = fb.sh as f64;
    for clipped in near_tris {
        let clip3 = clipped.clip;
        let inv_w = [1.0 / clip3[0][3], 1.0 / clip3[1][3], 1.0 / clip3[2][3]];
        let scr = [
            [
                (clip3[0][0] * inv_w[0] + 1.0) * 0.5 * sw_f,
                (1.0 - clip3[0][1] * inv_w[0]) * 0.5 * sh_f,
                clip3[0][2] * inv_w[0],
            ],
            [
                (clip3[1][0] * inv_w[1] + 1.0) * 0.5 * sw_f,
                (1.0 - clip3[1][1] * inv_w[1]) * 0.5 * sh_f,
                clip3[1][2] * inv_w[1],
            ],
            [
                (clip3[2][0] * inv_w[2] + 1.0) * 0.5 * sw_f,
                (1.0 - clip3[2][1] * inv_w[2]) * 0.5 * sh_f,
                clip3[2][2] * inv_w[2],
            ],
        ];
        let area = edge_fn_2d(scr[0], scr[1], scr[2]);
        if area.abs() <= 1e-8 {
            continue;
        }
        let Some((min_x, max_x)) = clamp_inclusive_pixel_bounds(
            scr[0][0].min(scr[1][0]).min(scr[2][0]).floor() as f32,
            scr[0][0].max(scr[1][0]).max(scr[2][0]).ceil() as f32,
            fb.sw,
        ) else {
            continue;
        };
        let Some((min_y, max_y)) = clamp_inclusive_pixel_bounds(
            scr[0][1].min(scr[1][1]).min(scr[2][1]).floor() as f32,
            scr[0][1].max(scr[1][1]).max(scr[2][1]).ceil() as f32,
            fb.sh,
        ) else {
            continue;
        };
        let inv_area = 1.0 / area;
        for py in min_y..=max_y {
            let fy = (py as f64) + 0.5;
            for px in min_x..=max_x {
                let fx = (px as f64) + 0.5;
                let pt = [fx, fy, 0.0];
                let w0 = edge_fn_2d(scr[1], scr[2], pt) * inv_area;
                let w1 = edge_fn_2d(scr[2], scr[0], pt) * inv_area;
                let w2 = edge_fn_2d(scr[0], scr[1], pt) * inv_area;
                if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                    continue;
                }
                let raw_z = (w0 * scr[0][2] + w1 * scr[1][2] + w2 * scr[2][2]) as f32;
                if !(0.0..=1.0).contains(&raw_z) {
                    continue;
                }
                let z_ndc = (raw_z - 1.5e-4).max(0.0);
                let idx = py * fb.sw + px;
                if z_ndc >= fb.depth[idx] {
                    continue;
                }
                let denom = (w0 * inv_w[0] + w1 * inv_w[1] + w2 * inv_w[2]).max(1e-18);
                let b0 = (w0 * inv_w[0]) / denom;
                let b1 = (w1 * inv_w[1]) / denom;
                let b2 = (w2 * inv_w[2]) / denom;
                let world_p = add3(
                    add3(scale3(clipped.p[0], b0), scale3(clipped.p[1], b1)),
                    scale3(clipped.p[2], b2),
                );
                let mut n = normalize_or(
                    add3(
                        add3(scale3(clipped.n[0], b0), scale3(clipped.n[1], b1)),
                        scale3(clipped.n[2], b2),
                    ),
                    [0.0, 0.0, 1.0],
                );
                let view_dir = normalize_or(sub3(eye, world_p), [0.0, -1.0, 1.0]);
                if dot3(n, view_dir) < 0.0 {
                    n = scale3(n, -1.0);
                }
                let hemi = (0.5 + 0.5 * n[2]) as f32;
                let ndotl_key = dot3(n, key_dir).max(0.0) as f32;
                let ndotl_fill = dot3(n, fill_dir).max(0.0) as f32;
                let ndotl_rim = dot3(n, rim_dir).max(0.0) as f32;
                let shade =
                    (0.78 + 0.08 * hemi + 0.16 * ndotl_key + 0.06 * ndotl_fill + 0.04 * ndotl_rim)
                        .clamp(0.82, 1.04);
                let lit = [albedo[0] * shade, albedo[1] * shade, albedo[2] * shade];
                if is_translucent {
                    fb.blend_pixel(px, py, lit, alpha);
                } else {
                    fb.write_opaque_pixel(px, py, z_ndc, lit);
                }
            }
        }
    }
}

fn shade_fragment(ctx: &ShadeContext<'_>, n: [f64; 3], view_dir: [f64; 3], curv: f32) -> [f32; 3] {
    match ctx.scene.shading {
        ShadingMode::ShadedWithEdges | ShadingMode::Wireframe => shade_matte_pbr(ctx, n, view_dir),
        ShadingMode::HiddenLine => {
            let base = ctx.hidden_line_lin;
            let ndotl = dot3(n, ctx.key_dir).max(0.0) as f32;
            let k = 0.92 + 0.08 * ndotl;
            [base[0] * k, base[1] * k, base[2] * k]
        }
        ShadingMode::Zebra => {
            // Reflect view vector across surface normal for high-contrast continuity stripes.
            let v_dot_n = dot3(view_dir, n);
            let refl = sub3(scale3(n, 2.0 * v_dot_n), view_dir);
            let coord = dot3(refl, ctx.zebra_axis);
            let freq = f64::from(ctx.scene.zebra_freq.max(1));
            let s = (coord * freq * std::f64::consts::PI).sin();
            let band = smoothstep_f32(-0.14, 0.14, s as f32);
            let v = 0.04 + 0.92 * band;
            [v, v, v]
        }
        ShadingMode::Curvature => {
            let t = (curv * (ctx.scene.curvature_scale as f32)).clamp(0.0, 1.0);
            let srgb = curvature_ramp_srgb(t);
            srgb_to_linear(srgb)
        }
        ShadingMode::DraftAngle => {
            let min_draft = ctx.scene.min_draft_deg.max(0.1);
            let sin_draft = dot3(n, ctx.pull_dir).clamp(-1.0, 1.0);
            let draft_deg = sin_draft.asin().to_degrees() as f32;
            let lin = if draft_deg >= min_draft {
                ctx.draft_core_lin
            } else if draft_deg <= -min_draft {
                ctx.draft_cavity_lin
            } else {
                ctx.draft_marginal_lin
            };
            let shade = 0.65 + 0.35 * (dot3(n, ctx.key_dir).max(0.0) as f32);
            [lin[0] * shade, lin[1] * shade, lin[2] * shade]
        }
        ShadingMode::RealisticPbr => {
            let n_f32 = [n[0] as f32, n[1] as f32, n[2] as f32];
            let v_f32 = [view_dir[0] as f32, view_dir[1] as f32, view_dir[2] as f32];
            let l_f32 = [
                ctx.key_dir[0] as f32,
                ctx.key_dir[1] as f32,
                ctx.key_dir[2] as f32,
            ];
            let hemi_ao = (0.65 + 0.35 * (0.5 + 0.5 * n_f32[2])).clamp(0.0, 1.0);
            let hdr = eval_cook_torrance_pbr_ext(
                ctx.albedo_lin,
                ctx.pbr_params,
                n_f32,
                v_f32,
                l_f32,
                [2.6, 2.55, 2.48],
                ctx.scene.hdri_env,
                hemi_ao,
            );
            aces_tonemap(hdr)
        }
    }
}

fn shade_matte_pbr(ctx: &ShadeContext<'_>, n: [f64; 3], v: [f64; 3]) -> [f32; 3] {
    let n_dot_v = dot3(n, v).max(1e-4) as f32;

    // Hemisphere ambient occlusion softly differentiates underside faces.
    let hemi = (0.5 + 0.5 * n[2]) as f32;
    let ao = 0.55 + 0.45 * hemi;
    let diffuse_tint = ctx.diffuse_tint_lin;
    let f0 = ctx.f0_matte;

    let mut total = [
        diffuse_tint[0] * ctx.amb_base * ao,
        diffuse_tint[1] * ctx.amb_base * ao,
        diffuse_tint[2] * ctx.amb_base * ao,
    ];

    // Dual-lobe specular + Lambertian key, cool fill, and rim lighting.
    let lights = [
        (ctx.key_dir, [1.05_f32, 1.03, 0.99]),
        (ctx.fill_dir, [0.34_f32, 0.40, 0.48]),
        (ctx.rim_dir, [0.26_f32, 0.29, 0.34]),
    ];
    let x = 1.0 - n_dot_v;
    let x2 = x * x;
    let fresnel = x2 * x2;
    let f_term = [
        f0[0] + (1.0 - f0[0]) * fresnel,
        f0[1] + (1.0 - f0[1]) * fresnel,
        f0[2] + (1.0 - f0[2]) * fresnel,
    ];

    for (l_dir, l_col) in lights {
        let n_dot_l = dot3(n, l_dir).max(0.0) as f32;
        if n_dot_l <= 0.0 {
            continue;
        }
        let h = normalize_or(add3(l_dir, v), n);
        let n_dot_h = dot3(n, h).max(0.0) as f32;
        let spec_scalar = if n_dot_h > 0.0 {
            let lobe1 = n_dot_h.powf(ctx.spec_pow_broad) * ctx.spec_weight_broad;
            let lobe2 = n_dot_h.powf(ctx.spec_pow_tight) * ctx.spec_weight_tight;
            (lobe1 + lobe2) * n_dot_l
        } else {
            0.0
        };

        for c in 0..3 {
            total[c] += (diffuse_tint[c] * n_dot_l + f_term[c] * spec_scalar) * l_col[c];
        }
    }

    total
}

#[inline]
fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

#[inline]
pub(super) fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn curvature_ramp_srgb(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t / 0.25;
        [0.14, 0.34 + 0.42 * u, 0.78 + 0.14 * u]
    } else if t < 0.55 {
        let u = (t - 0.25) / 0.30;
        [0.14 + 0.18 * u, 0.76 + 0.12 * u, 0.92 - 0.56 * u]
    } else if t < 0.80 {
        let u = (t - 0.55) / 0.25;
        [0.32 + 0.62 * u, 0.88 - 0.12 * u, 0.36 - 0.26 * u]
    } else {
        let u = (t - 0.80) / 0.20;
        [0.94, 0.76 - 0.54 * u, 0.10 + 0.10 * u]
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_section_cap(
    scene: &CadScene,
    body: &SceneBody,
    palette: &ThemePalette,
    plane: &SectionPlane,
    all_planes: &[SectionPlane],
    plane_idx: usize,
    segs: &[([f64; 3], [f64; 3])],
    segs_2d: &mut Vec<([f64; 2], [f64; 2])>,
    vp: &[[f64; 4]; 4],
    aspect: f64,
    fb: &mut FrameBuffer,
) {
    let plane_n = normalize_or(plane.normal, [0.0, 0.0, 1.0]);
    let (u_ax, v_ax) = orthonormal_basis(plane_n);

    let project_uv = |p: [f64; 3]| -> [f64; 2] {
        let rel = sub3(p, plane.origin);
        [dot3(rel, u_ax), dot3(rel, v_ax)]
    };

    segs_2d.clear();
    let mut min_x = fb.sw;
    let mut max_x = 0usize;
    let mut min_y = fb.sh;
    let mut max_y = 0usize;
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;

    for &(a, b) in segs {
        let ua = project_uv(a);
        let ub = project_uv(b);
        min_u = min_u.min(ua[0]).min(ub[0]);
        max_u = max_u.max(ua[0]).max(ub[0]);
        segs_2d.push((ua, ub));

        for pt in [a, b] {
            let clip = mul_mat4_vec4(vp, [pt[0], pt[1], pt[2], 1.0]);
            if clip[3] > 1e-6 {
                let nx = clip[0] / clip[3];
                let ny = clip[1] / clip[3];
                let sx =
                    ((nx + 1.0) * 0.5 * (fb.sw as f64)).clamp(0.0, (fb.sw - 1) as f64) as usize;
                let sy =
                    ((1.0 - ny) * 0.5 * (fb.sh as f64)).clamp(0.0, (fb.sh - 1) as f64) as usize;
                min_x = min_x.min(sx.saturating_sub(2));
                max_x = max_x.max((sx + 2).min(fb.sw - 1));
                min_y = min_y.min(sy.saturating_sub(2));
                max_y = max_y.max((sy + 2).min(fb.sh - 1));
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return;
    }

    let base_srgb = plane.cap_color.unwrap_or([
        palette.section_cap[0],
        palette.section_cap[1],
        palette.section_cap[2],
    ]);
    let cap_lin = srgb_to_linear(base_srgb);
    let key_dir = normalize_or([0.55, -0.45, 0.70], [0.0, 0.0, 1.0]);
    let fill_dir = normalize_or([-0.60, 0.50, 0.35], [0.0, 0.0, 1.0]);
    let hemi = (0.5 + 0.5 * plane_n[2]) as f32;
    let ndotl = dot3(plane_n, key_dir).max(0.0) as f32;
    let ndot_fill = dot3(plane_n, fill_dir).max(0.0) as f32;
    let shade = (0.34 + 0.30 * hemi + 0.52 * ndotl + 0.16 * ndot_fill).clamp(0.32, 1.08);
    let lit_cap = [cap_lin[0] * shade, cap_lin[1] * shade, cap_lin[2] * shade];
    let hatch_pitch = ((max_u - min_u).abs() / 18.0).max(0.5);
    let fea_cap_samples = if scene.scalar_legend.is_some()
        || scene.fea_post.plot_mode == FeaPlotMode::FactorOfSafety
    {
        body.vertex_scalars
            .as_deref()
            .map(|scalars| collect_section_scalar_samples(&body.mesh, scalars, plane))
    } else {
        None
    };

    for py in min_y..=max_y {
        let ndc_y = 1.0 - 2.0 * (((py as f64) + 0.5) / (fb.sh as f64));
        for px in min_x..=max_x {
            let ndc_x = 2.0 * (((px as f64) + 0.5) / (fb.sw as f64)) - 1.0;
            let (ray_o, ray_d) = scene.camera.screen_ray(ndc_x, ndc_y, aspect);
            let denom = dot3(ray_d, plane_n);
            if denom.abs() <= 1e-9 {
                continue;
            }
            let t = dot3(sub3(plane.origin, ray_o), plane_n) / denom;
            if t <= 0.0 {
                continue;
            }
            let p_hit = add3(ray_o, scale3(ray_d, t));
            if all_planes
                .iter()
                .enumerate()
                .any(|(i, other)| i != plane_idx && other.signed_distance(p_hit) > 1e-6)
            {
                continue;
            }

            let clip = mul_mat4_vec4(vp, [p_hit[0], p_hit[1], p_hit[2], 1.0]);
            if clip[3] <= 1e-6 {
                continue;
            }
            let z_cap = (clip[2] / clip[3]) as f32;
            let idx = py * fb.sw + px;
            if !(0.0..=1.0).contains(&z_cap) || z_cap >= fb.depth[idx] {
                continue;
            }

            let uv = project_uv(p_hit);
            if !point_in_segments_even_odd(uv, segs_2d) {
                continue;
            }

            let mut col = if let Some(samples) = fea_cap_samples.as_deref()
                && let Some(scalar_val) = sample_section_scalar_idw(p_hit, samples)
            {
                if scene.fea_post.iso_clip_enabled
                    && (f64::from(scalar_val) < scene.fea_post.iso_clip_min
                        || f64::from(scalar_val) > scene.fea_post.iso_clip_max)
                {
                    continue;
                }
                let srgb =
                    eval_fea_scalar_srgb(scalar_val, &scene.fea_post, scene.scalar_legend.as_ref());
                let base_lin = srgb_to_linear(srgb);
                [
                    base_lin[0] * shade,
                    base_lin[1] * shade,
                    base_lin[2] * shade,
                ]
            } else {
                lit_cap
            };
            if scene.section.hatch_caps {
                let hatch_coord = if plane_idx.is_multiple_of(2) {
                    uv[0] + uv[1]
                } else {
                    uv[0] - uv[1]
                };
                let diag = (hatch_coord / hatch_pitch).rem_euclid(1.0);
                if !(0.18..=0.82).contains(&diag) {
                    col = [col[0] * 0.62, col[1] * 0.62, col[2] * 0.62];
                }
            }
            fb.write_opaque_pixel(px, py, z_cap, col);
        }
    }
}

fn point_in_segments_even_odd(pt: [f64; 2], segs: &[([f64; 2], [f64; 2])]) -> bool {
    let mut inside = false;
    for &(a, b) in segs {
        let cond = (a[1] > pt[1]) != (b[1] > pt[1]);
        if cond {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

#[inline]
fn edge_fn_2d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
