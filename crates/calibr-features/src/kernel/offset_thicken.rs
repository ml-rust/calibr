//! Solid and open-shell offsetting, thickening, and curved-face offset operations.

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, Curve, Curve2d, EdgeId, EvolutionHistory, EvolutionKind, Face,
    FaceEvolution, FaceId, OriginFeature, SewConfig, ShellId, Surface, TopoTag, VertexId,
    offset_solid, sew_faces, thicken_open_shell,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};
use calibr_model::BodyId;

use crate::error::FeatureError;
use crate::spec::{ConeSpec, SphereSpec, ThickenSpec, TorusSpec};

use super::booleans::kernel_boolean;
use super::helpers::{
    HistoryRoleKind, add3, dot3, enrich_step_history, norm3, normalize3, scale3, sub3,
};
use super::primitives::{kernel_cone, kernel_sphere, kernel_torus};
use super::sheet_metal::vpt;
use super::solid::KernelSolid;
use super::surface::{
    build_open_nurbs_face_solid, build_open_nurbs_face_solid_with_sense,
    pack_faces_into_open_shell_solid,
};

/// Uniformly offsets every face of `target` along its outward normal by `distance`.
///
/// Supports both closed manifold solids and open surface shells.
pub fn kernel_offset_solid(
    target: &KernelSolid,
    distance: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if target.validate().is_err() && target.validate_open_shell().is_ok() {
        return kernel_offset_open_shell(target, distance, OriginFeature::new(0, 0));
    }
    let mut model = target.model.clone();
    let (solid, hist) = offset_solid(&mut model, target.solid, distance)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

fn is_full_domain_nurbs_face(model: &BrepModel, face: &Face, ns: &NurbsSurface) -> bool {
    if !face.inner_loops.is_empty() {
        return false;
    }
    let Ok(ces) = model.loop_coedges(face.outer_loop) else {
        return false;
    };
    if ces.len() != 4 {
        return false;
    }
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let (Ok(p00), Ok(p10), Ok(p11), Ok(p01)) = (
        ns.eval(u0, v0),
        ns.eval(u1, v0),
        ns.eval(u1, v1),
        ns.eval(u0, v1),
    ) else {
        return false;
    };
    let expected = [p00, p10, p11, p01];
    for (ce_id, exp_pt) in ces.into_iter().zip(expected) {
        let Some(ce) = model.coedges.get(ce_id) else {
            return false;
        };
        let Some(edge) = model.edges.get(ce.edge) else {
            return false;
        };
        let v_start = if ce.sense { edge.start } else { edge.end };
        let Some(v) = model.vertices.get(v_start) else {
            return false;
        };
        if norm3(sub3(v.point, exp_pt)) > 1e-5 {
            return false;
        }
    }
    true
}

fn offset_point_on_surface_or_probe(
    surf: &Surface,
    point: [f64; 3],
    signed_dist: f64,
) -> Result<[f64; 3], FeatureError> {
    if signed_dist == 0.0 {
        return Ok(point);
    }
    let (u, v) = surf.uv_project(point)?;
    let normal = match surf.try_normal(u, v) {
        Ok(n) => n,
        Err(_) => {
            if let Surface::Nurbs(ns) = surf {
                let (u0, u1) = ns.domain_u();
                let (v0, v1) = ns.domain_v();
                let du = 1e-4 * (u1 - u0);
                let dv = 1e-4 * (v1 - v0);
                let u_probe = u.clamp(u0 + du, u1 - du);
                let v_probe = v.clamp(v0 + dv, v1 - dv);
                ns.normal(u_probe, v_probe).map_err(BrepError::from)?
            } else {
                surf.try_normal(u, v)?
            }
        }
    };
    Ok(add3(point, scale3(normal, signed_dist)))
}

fn offset_curve_on_surface(
    surf: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    ce_sense: bool,
    signed_dist: f64,
) -> Result<(Curve, (f64, f64)), FeatureError> {
    let (t_start, t_end) = if ce_sense {
        t_range
    } else {
        (t_range.1, t_range.0)
    };
    if matches!(curve, Curve::Line { .. })
        && matches!(
            surf,
            Surface::Plane { .. } | Surface::Cylinder { .. } | Surface::Cone { .. }
        )
    {
        let p0 = offset_point_on_surface_or_probe(surf, curve.try_eval(t_start)?, signed_dist)?;
        let p1 = offset_point_on_surface_or_probe(surf, curve.try_eval(t_end)?, signed_dist)?;
        let seg = sub3(p1, p0);
        let len = norm3(seg);
        if len > 1e-12 {
            return Ok((
                Curve::Line {
                    origin: p0,
                    dir: scale3(seg, 1.0 / len),
                },
                (0.0, len),
            ));
        }
    }
    const SAMPLES: usize = 17;
    let mut pts = Vec::with_capacity(SAMPLES);
    for k in 0..SAMPLES {
        let frac = (k as f64) / ((SAMPLES - 1) as f64);
        let t = t_start + (t_end - t_start) * frac;
        let p = curve.try_eval(t)?;
        pts.push(offset_point_on_surface_or_probe(surf, p, signed_dist)?);
    }
    let nc = NurbsCurve::interpolate(&pts, 3).map_err(BrepError::from)?;
    let dom = nc.domain();
    Ok((Curve::Nurbs(nc), dom))
}

fn build_offset_loop_edges(
    src: &BrepModel,
    dst: &mut BrepModel,
    orig_surf: &Surface,
    loop_id: cadr::brep::LoopId,
    signed_dist: f64,
) -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, FeatureError> {
    let ces = src.loop_coedges(loop_id)?;
    let mut segments = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = src
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = src
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let (off_curve, off_range) =
            offset_curve_on_surface(orig_surf, &edge.curve, edge.t_range, ce.sense, signed_dist)?;
        let p0 = off_curve.try_eval(off_range.0)?;
        segments.push((off_curve, off_range, p0));
    }
    let mut verts = Vec::with_capacity(segments.len());
    for (_, _, p0) in &segments {
        verts.push(dst.add_vertex(*p0)?);
    }
    let n = segments.len();
    let mut out = Vec::with_capacity(n);
    for (idx, (off_curve, off_range, _)) in segments.into_iter().enumerate() {
        let v_start = verts[idx];
        let v_end = verts[(idx + 1) % n];
        let eid = dst.add_edge(v_start, v_end, off_curve, off_range);
        out.push((eid, true, None));
    }
    Ok(out)
}

fn clamp_interior_probe(val: f64, lo: f64, hi: f64, eps: f64) -> f64 {
    if (val - lo).abs() <= eps {
        (lo + eps).min(hi)
    } else if (hi - val).abs() <= eps {
        (hi - eps).max(lo)
    } else {
        val
    }
}

fn accumulate_edge_normal_fallback(
    ns: &NurbsSurface,
    u_probe: f64,
    v_probe: f64,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
) -> Option<[f64; 3]> {
    let mut acc = [0.0, 0.0, 0.0];
    for k in 0..8 {
        let s = (k as f64 + 0.5) / 8.0;
        let vk = v_min + (v_max - v_min) * s;
        if let Ok(nk) = ns.normal(u_probe, vk) {
            acc = add3(acc, nk);
        }
    }
    let len = norm3(acc);
    if len > 1e-12 {
        return Some(scale3(acc, 1.0 / len));
    }
    let mut acc_u = [0.0, 0.0, 0.0];
    for k in 0..8 {
        let s = (k as f64 + 0.5) / 8.0;
        let uk = u_min + (u_max - u_min) * s;
        if let Ok(nk) = ns.normal(uk, v_probe) {
            acc_u = add3(acc_u, nk);
        }
    }
    let len_u = norm3(acc_u);
    if len_u > 1e-12 {
        return Some(scale3(acc_u, 1.0 / len_u));
    }
    ns.normal(0.5 * (u_min + u_max), 0.5 * (v_min + v_max)).ok()
}

fn eval_nurbs_offset_pt(
    ns: &NurbsSurface,
    u: f64,
    v: f64,
    distance: f64,
) -> Result<[f64; 3], FeatureError> {
    let p = ns.eval(u, v).map_err(BrepError::from)?;
    let n = match ns.normal(u, v) {
        Ok(n) => n,
        Err(orig_err) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let u_probe = clamp_interior_probe(u, u_min, u_max, 1e-5 * (u_max - u_min));
            let v_probe = clamp_interior_probe(v, v_min, v_max, 1e-5 * (v_max - v_min));
            match ns.normal(u_probe, v_probe) {
                Ok(n_in) => n_in,
                Err(_) => accumulate_edge_normal_fallback(
                    ns, u_probe, v_probe, u_min, u_max, v_min, v_max,
                )
                .ok_or_else(|| BrepError::from(orig_err))?,
            }
        }
    };
    Ok(add3(p, scale3(n, distance)))
}

fn check_nurbs_offset_foldback_local(ns: &NurbsSurface, distance: f64) -> Result<(), FeatureError> {
    const CHECK_SAMPLES: usize = 16;
    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    let abs_d = distance.abs();
    for iu in 0..=CHECK_SAMPLES {
        let u = u_min + (u_max - u_min) * ((iu as f64) / (CHECK_SAMPLES as f64));
        for iv in 0..=CHECK_SAMPLES {
            let v = v_min + (v_max - v_min) * ((iv as f64) / (CHECK_SAMPLES as f64));
            let Ok((k1, k2)) = ns.principal_curvatures(u, v) else {
                continue;
            };
            for k in [k1, k2] {
                if k.is_finite() && k * distance > 0.0 {
                    let min_radius = 1.0 / k.abs();
                    if min_radius <= abs_d + 1e-12 {
                        return Err(BrepError::SelfIntersectingOffset(format!(
                            "NURBS offset distance {distance} folds surface at ({u:.4}, {v:.4}): \
                             min radius of curvature {min_radius:.6} <= |distance| ({abs_d:.6})"
                        ))
                        .into());
                    }
                }
            }
        }
    }
    Ok(())
}

fn initial_offset_axis_params_local(
    knots: &[f64],
    d_min: f64,
    d_max: f64,
    degree: usize,
    num_ctrl: usize,
) -> Vec<f64> {
    let mut breaks = vec![d_min];
    for &k in knots {
        if k > *breaks.last().unwrap_or(&d_min) + 1e-12 && k < d_max - 1e-12 {
            breaks.push(k);
        }
    }
    breaks.push(d_max);
    let n_spans = breaks.len().saturating_sub(1).max(1);
    let sub_per_span = if degree <= 1 && num_ctrl <= 2 && n_spans == 1 {
        3
    } else {
        let min_total = (num_ctrl * 2).clamp(8, 16);
        (degree + 1)
            .max(3)
            .max(min_total.div_ceil(n_spans))
            .min((16 / n_spans).max(2))
    };
    let mut out = Vec::with_capacity(n_spans * sub_per_span + 1);
    for (idx, w) in breaks.windows(2).enumerate() {
        let start = usize::from(idx > 0);
        for s in start..=sub_per_span {
            out.push(w[0] + (w[1] - w[0]) * ((s as f64) / (sub_per_span as f64)));
        }
    }
    out
}

fn averaged_grid_centripetal_params_local(grid: &[Vec<[f64; 3]>]) -> (Vec<f64>, Vec<f64>) {
    let nu = grid.len();
    let nv = grid[0].len();
    let mut u_bar = vec![0.0_f64; nu];
    let mut u_count = 0usize;
    for j in 0..nv {
        let mut chord = vec![0.0_f64; nu];
        for i in 1..nu {
            chord[i] = chord[i - 1] + norm3(sub3(grid[i][j], grid[i - 1][j])).sqrt();
        }
        let total = chord[nu - 1];
        if total > 1e-14 {
            for (slot, &c) in u_bar.iter_mut().zip(chord.iter()).skip(1) {
                *slot += c / total;
            }
            u_count += 1;
        }
    }
    if u_count > 0 {
        for val in &mut u_bar[1..nu - 1] {
            *val /= u_count as f64;
        }
        u_bar[nu - 1] = 1.0;
    } else {
        for (i, val) in u_bar.iter_mut().enumerate() {
            *val = (i as f64) / ((nu - 1) as f64);
        }
    }

    let mut v_bar = vec![0.0_f64; nv];
    let mut v_count = 0usize;
    for row in grid {
        let mut chord = vec![0.0_f64; nv];
        for j in 1..nv {
            chord[j] = chord[j - 1] + norm3(sub3(row[j], row[j - 1])).sqrt();
        }
        let total = chord[nv - 1];
        if total > 1e-14 {
            for (slot, &c) in v_bar.iter_mut().zip(chord.iter()).skip(1) {
                *slot += c / total;
            }
            v_count += 1;
        }
    }
    if v_count > 0 {
        for val in &mut v_bar[1..nv - 1] {
            *val /= v_count as f64;
        }
        v_bar[nv - 1] = 1.0;
    } else {
        for (j, val) in v_bar.iter_mut().enumerate() {
            *val = (j as f64) / ((nv - 1) as f64);
        }
    }

    (u_bar, v_bar)
}

fn local_project_nurbs_err_local(
    surf: &NurbsSurface,
    target: [f64; 3],
    init_u: f64,
    init_v: f64,
) -> f64 {
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let mut u = init_u.clamp(u0, u1);
    let mut v = init_v.clamp(v0, v1);
    let mut best = f64::INFINITY;
    for _ in 0..8 {
        let Ok(ders) = surf.eval_derivatives(u, v, 1) else {
            break;
        };
        let p = ders[0][0];
        let du = ders[1][0];
        let dv = ders[0][1];
        let r = sub3(p, target);
        let dist = norm3(r);
        if dist < best {
            best = dist;
        }
        if dist <= 1e-12 {
            break;
        }
        let j_uu = dot3(du, du) + 1e-14;
        let j_vv = dot3(dv, dv) + 1e-14;
        let j_uv = dot3(du, dv);
        let g_u = dot3(r, du);
        let g_v = dot3(r, dv);
        let det = j_uu * j_vv - j_uv * j_uv;
        if det.abs() <= 1e-28 {
            break;
        }
        let step_u = (-g_u * j_vv + g_v * j_uv) / det;
        let step_v = (-j_uu * g_v + j_uv * g_u) / det;
        let nu = (u + step_u).clamp(u0, u1);
        let nv = (v + step_v).clamp(v0, v1);
        if (nu - u).abs() <= 1e-14 && (nv - v).abs() <= 1e-14 {
            break;
        }
        u = nu;
        v = nv;
    }
    best
}

fn refine_axis_params_local(
    params: &[f64],
    interval_err: &[f64],
    tol: f64,
    max_samples: usize,
) -> Vec<f64> {
    let budget = max_samples.saturating_sub(params.len());
    if budget == 0 {
        return params.to_vec();
    }
    let axis_max = interval_err.iter().copied().fold(0.0_f64, f64::max);
    let mark_thresh = (0.25 * axis_max).max(tol);
    let mut candidates: Vec<(usize, f64)> = interval_err
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e > mark_thresh)
        .map(|(i, &e)| (i, e))
        .collect();
    if candidates.is_empty() {
        candidates = interval_err
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e > tol)
            .map(|(i, &e)| (i, e))
            .collect();
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(budget);
    let mut split_flags = vec![false; interval_err.len()];
    for (idx, _) in candidates {
        split_flags[idx] = true;
    }
    let mut out = Vec::with_capacity(params.len() + budget);
    out.push(params[0]);
    for (i, w) in params.windows(2).enumerate() {
        if split_flags[i] {
            out.push(0.5 * (w[0] + w[1]));
        }
        out.push(w[1]);
    }
    out
}

fn offset_nurbs_surface_separable(
    ns: &NurbsSurface,
    distance: f64,
    fit_tol: f64,
) -> Result<NurbsSurface, FeatureError> {
    const MAX_AXIS_SAMPLES: usize = 49;
    const MAX_PASSES: usize = 6;
    if distance == 0.0 {
        return Ok(ns.clone());
    }
    check_nurbs_offset_foldback_local(ns, distance)?;
    let (u_min, u_max) = ns.domain_u();
    let (v_min, v_max) = ns.domain_v();
    let mut us =
        initial_offset_axis_params_local(ns.knots_u(), u_min, u_max, ns.degree_u(), ns.num_u());
    let mut vs =
        initial_offset_axis_params_local(ns.knots_v(), v_min, v_max, ns.degree_v(), ns.num_v());
    let mut best_surf: Option<NurbsSurface> = None;

    for _ in 0..MAX_PASSES {
        let nu = us.len();
        let nv = vs.len();
        let mut grid = Vec::with_capacity(nu);
        for &u in &us {
            let mut row = Vec::with_capacity(nv);
            for &v in &vs {
                row.push(eval_nurbs_offset_pt(ns, u, v, distance)?);
            }
            grid.push(row);
        }
        let deg_u = 3usize.min(nu - 1);
        let deg_v = 3usize.min(nv - 1);
        let offset_surf =
            NurbsSurface::interpolate(&grid, deg_u, deg_v).map_err(BrepError::from)?;
        let (u_bar, v_bar) = averaged_grid_centripetal_params_local(&grid);

        let mut err_u = vec![0.0_f64; nu - 1];
        for (iu, eu_slot) in err_u.iter_mut().enumerate() {
            let u_mid = 0.5 * (us[iu] + us[iu + 1]);
            let u_off = 0.5 * (u_bar[iu] + u_bar[iu + 1]);
            for (&v_val, &v_off) in vs.iter().zip(v_bar.iter()) {
                let p_exact = eval_nurbs_offset_pt(ns, u_mid, v_val, distance)?;
                let p_approx = offset_surf.eval(u_off, v_off).map_err(BrepError::from)?;
                let mut err = norm3(sub3(p_exact, p_approx));
                if err > fit_tol {
                    err = err.min(local_project_nurbs_err_local(
                        &offset_surf,
                        p_exact,
                        u_off,
                        v_off,
                    ));
                }
                if err > *eu_slot {
                    *eu_slot = err;
                }
            }
        }

        let mut err_v = vec![0.0_f64; nv - 1];
        for (iv, ev_slot) in err_v.iter_mut().enumerate() {
            let v_mid = 0.5 * (vs[iv] + vs[iv + 1]);
            let v_off = 0.5 * (v_bar[iv] + v_bar[iv + 1]);
            for (&u_val, &u_off) in us.iter().zip(u_bar.iter()) {
                let p_exact = eval_nurbs_offset_pt(ns, u_val, v_mid, distance)?;
                let p_approx = offset_surf.eval(u_off, v_off).map_err(BrepError::from)?;
                let mut err = norm3(sub3(p_exact, p_approx));
                if err > fit_tol {
                    err = err.min(local_project_nurbs_err_local(
                        &offset_surf,
                        p_exact,
                        u_off,
                        v_off,
                    ));
                }
                if err > *ev_slot {
                    *ev_slot = err;
                }
            }
        }

        let max_err = err_u
            .iter()
            .chain(err_v.iter())
            .copied()
            .fold(0.0_f64, f64::max);
        if max_err <= fit_tol {
            return Ok(offset_surf);
        }

        best_surf = Some(offset_surf);
        let next_us = refine_axis_params_local(&us, &err_u, fit_tol, MAX_AXIS_SAMPLES);
        let next_vs = refine_axis_params_local(&vs, &err_v, fit_tol, MAX_AXIS_SAMPLES);
        if next_us.len() == us.len() && next_vs.len() == vs.len() {
            break;
        }
        us = next_us;
        vs = next_vs;
    }

    best_surf.ok_or_else(|| {
        FeatureError::Kernel(BrepError::DegenerateTopology(
            "failed to construct adaptive NURBS offset surface".to_string(),
        ))
    })
}

/// Offsets an open surface shell `target` along its face normals by `distance`.
pub fn kernel_offset_open_shell(
    target: &KernelSolid,
    distance: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !distance.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "open shell offset distance must be finite, got {distance}"
        )));
    }
    let face_ids = target.face_ids();
    if face_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "offset open shell target has no faces".to_string(),
        ));
    }
    if distance == 0.0 {
        let model = target.model.clone();
        let ks = KernelSolid::new(model, target.solid)?;
        ks.validate_open_shell()?;
        let mut hist = EvolutionHistory::new();
        enrich_step_history(
            Some((target, &[])),
            None,
            &ks,
            origin,
            HistoryRoleKind::Surface,
            &mut hist,
        )?;
        return Ok((ks, hist));
    }

    if face_ids.len() == 1
        && let Some(face) = target.model.faces.get(face_ids[0])
        && let Surface::Nurbs(ref ns) = face.surface
        && is_full_domain_nurbs_face(&target.model, face, ns)
    {
        let signed_dist = if face.sense { distance } else { -distance };
        let off_ns = offset_nurbs_surface_separable(ns, signed_dist, 1e-4)?;
        let (ks, mut hist) = build_open_nurbs_face_solid_with_sense(off_ns, face.sense, origin)?;
        enrich_step_history(
            Some((target, &[])),
            None,
            &ks,
            origin,
            HistoryRoleKind::Surface,
            &mut hist,
        )?;
        return Ok((ks, hist));
    }

    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let mut built_faces = Vec::with_capacity(face_ids.len());
    for fid in face_ids {
        let face = target
            .model
            .faces
            .get(fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {fid:?}")))?;
        let signed_dist = if face.sense { distance } else { -distance };
        let off_surf = face.surface.offset(signed_dist)?;
        let outer = build_offset_loop_edges(
            &target.model,
            &mut work,
            &face.surface,
            face.outer_loop,
            signed_dist,
        )?;
        let mut inners = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inners.push(build_offset_loop_edges(
                &target.model,
                &mut work,
                &face.surface,
                in_lid,
                signed_dist,
            )?);
        }
        let new_fid = work.add_face_with_loops(tmp_shell, off_surf, face.sense, &outer, &inners)?;
        built_faces.push(new_fid);
    }

    if built_faces.len() > 1 {
        let _ = sew_faces(&mut work, &built_faces, &SewConfig::default())?;
    }
    let surviving: Vec<FaceId> = built_faces
        .into_iter()
        .filter(|fid| work.faces.contains(*fid))
        .collect();
    let (ks, mut hist) = pack_faces_into_open_shell_solid(&work, &surviving, origin)?;
    enrich_step_history(
        Some((target, &[])),
        None,
        &ks,
        origin,
        HistoryRoleKind::Surface,
        &mut hist,
    )?;
    Ok((ks, hist))
}

fn is_non_rational_distinct_quad(ns: &NurbsSurface) -> Result<bool, FeatureError> {
    if ns
        .control_points()
        .iter()
        .any(|c| (c[3] - 1.0).abs() > 1e-12)
    {
        return Ok(false);
    }
    let (u0, u1) = ns.domain_u();
    let (v0, v1) = ns.domain_v();
    let corners = [
        ns.eval(u0, v0).map_err(BrepError::from)?,
        ns.eval(u1, v0).map_err(BrepError::from)?,
        ns.eval(u1, v1).map_err(BrepError::from)?,
        ns.eval(u0, v1).map_err(BrepError::from)?,
    ];
    for (i, &pi) in corners.iter().enumerate() {
        for &pj in corners.iter().skip(i + 1) {
            if norm3(sub3(pi, pj)) <= 1e-4 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn add_oriented_quad_face(
    model: &mut BrepModel,
    shell_id: ShellId,
    surf: NurbsSurface,
    face_sense: bool,
    ccw_coedges: &[(EdgeId, bool, Option<Curve2d>); 4],
) -> Result<FaceId, FeatureError> {
    if face_sense {
        Ok(model.add_face_with_loops(shell_id, Surface::Nurbs(surf), true, ccw_coedges, &[])?)
    } else {
        let cw: Vec<(EdgeId, bool, Option<Curve2d>)> = ccw_coedges
            .iter()
            .rev()
            .map(|(eid, s, pc)| (*eid, !*s, pc.clone()))
            .collect();
        Ok(model.add_face_with_loops(shell_id, Surface::Nurbs(surf), false, &cw, &[])?)
    }
}

fn line_pillar_edge(
    model: &mut BrepModel,
    v_bot: VertexId,
    p_bot: [f64; 3],
    v_top: VertexId,
    p_top: [f64; 3],
) -> Option<(EdgeId, f64)> {
    let seg = sub3(p_top, p_bot);
    let len = norm3(seg);
    if !len.is_finite() || len <= 1e-6 {
        return None;
    }
    let eid = model.add_edge(
        v_bot,
        v_top,
        Curve::Line {
            origin: p_bot,
            dir: scale3(seg, 1.0 / len),
        },
        (0.0, len),
    );
    Some((eid, len))
}

fn quad_domain_coedges(
    edges: [EdgeId; 4],
    u_dom: (f64, f64),
    v_dom: (f64, f64),
) -> [(EdgeId, bool, Option<Curve2d>); 4] {
    let (u0, u1) = u_dom;
    let (v0, v1) = v_dom;
    let du = u1 - u0;
    let dv = v1 - v0;
    [
        (
            edges[0],
            true,
            Some(Curve2d::Line {
                origin: [u0, v0],
                dir: [du, 0.0],
            }),
        ),
        (
            edges[1],
            true,
            Some(Curve2d::Line {
                origin: [u1, v0],
                dir: [0.0, dv],
            }),
        ),
        (
            edges[2],
            false,
            Some(Curve2d::Line {
                origin: [u0, v1],
                dir: [du, 0.0],
            }),
        ),
        (
            edges[3],
            false,
            Some(Curve2d::Line {
                origin: [u0, v0],
                dir: [0.0, dv],
            }),
        ),
    ]
}

fn wall_pcurve(dom: (f64, f64), v_const: f64, reversed: bool) -> Curve2d {
    let (d0, d1) = dom;
    let span = d1 - d0;
    if reversed {
        Curve2d::Line {
            origin: [d1 / span, v_const],
            dir: [-1.0 / span, 0.0],
        }
    } else {
        Curve2d::Line {
            origin: [-d0 / span, v_const],
            dir: [1.0 / span, 0.0],
        }
    }
}

fn try_thicken_full_domain_nurbs_face(
    target: &KernelSolid,
    spec: &ThickenSpec,
    origin: OriginFeature,
) -> Result<Option<(KernelSolid, EvolutionHistory)>, FeatureError> {
    let face_ids = target.face_ids();
    if face_ids.len() != 1 {
        return Ok(None);
    }
    let Some(face) = target.model.faces.get(face_ids[0]) else {
        return Ok(None);
    };
    let Surface::Nurbs(ref orig_ns) = face.surface else {
        return Ok(None);
    };
    if !is_full_domain_nurbs_face(&target.model, face, orig_ns)
        || !is_non_rational_distinct_quad(orig_ns)?
    {
        return Ok(None);
    }

    let (d_top, d_bot) = if spec.symmetric {
        let half = 0.5 * spec.thickness_mm.abs();
        (half, -half)
    } else if spec.thickness_mm > 0.0 {
        (spec.thickness_mm, 0.0)
    } else {
        (0.0, spec.thickness_mm)
    };
    let signed_top = if face.sense { d_top } else { -d_top };
    let signed_bot = if face.sense { d_bot } else { -d_bot };
    let fit_tol = (spec.tolerance_mm * 0.01).clamp(1e-5, 1e-4);

    let top_ns = offset_nurbs_surface_separable(orig_ns, signed_top, fit_tol)?;
    let bot_ns = offset_nurbs_surface_separable(orig_ns, signed_bot, fit_tol)?;
    if !is_non_rational_distinct_quad(&top_ns)? || !is_non_rational_distinct_quad(&bot_ns)? {
        return Ok(None);
    }

    let (tu0, tu1) = top_ns.domain_u();
    let (tv0, tv1) = top_ns.domain_v();
    let (bu0, bu1) = bot_ns.domain_u();
    let (bv0, bv1) = bot_ns.domain_v();
    if (tu1 - tu0) <= 1e-12 || (tv1 - tv0) <= 1e-12 || (bu1 - bu0) <= 1e-12 || (bv1 - bv0) <= 1e-12
    {
        return Ok(None);
    }

    let tp = [
        top_ns.eval(tu0, tv0).map_err(BrepError::from)?,
        top_ns.eval(tu1, tv0).map_err(BrepError::from)?,
        top_ns.eval(tu1, tv1).map_err(BrepError::from)?,
        top_ns.eval(tu0, tv1).map_err(BrepError::from)?,
    ];
    let bp = [
        bot_ns.eval(bu0, bv0).map_err(BrepError::from)?,
        bot_ns.eval(bu1, bv0).map_err(BrepError::from)?,
        bot_ns.eval(bu1, bv1).map_err(BrepError::from)?,
        bot_ns.eval(bu0, bv1).map_err(BrepError::from)?,
    ];

    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();
    let tv = [
        model.add_vertex(tp[0])?,
        model.add_vertex(tp[1])?,
        model.add_vertex(tp[2])?,
        model.add_vertex(tp[3])?,
    ];
    let bv = [
        model.add_vertex(bp[0])?,
        model.add_vertex(bp[1])?,
        model.add_vertex(bp[2])?,
        model.add_vertex(bp[3])?,
    ];

    let top_curves = [
        top_ns.isocurve_v(tv0).map_err(BrepError::from)?,
        top_ns.isocurve_u(tu1).map_err(BrepError::from)?,
        top_ns.isocurve_v(tv1).map_err(BrepError::from)?,
        top_ns.isocurve_u(tu0).map_err(BrepError::from)?,
    ];
    let bot_curves = [
        bot_ns.isocurve_v(bv0).map_err(BrepError::from)?,
        bot_ns.isocurve_u(bu1).map_err(BrepError::from)?,
        bot_ns.isocurve_v(bv1).map_err(BrepError::from)?,
        bot_ns.isocurve_u(bu0).map_err(BrepError::from)?,
    ];

    let top_doms = [(tu0, tu1), (tv0, tv1), (tu0, tu1), (tv0, tv1)];
    let bot_doms = [(bu0, bu1), (bv0, bv1), (bu0, bu1), (bv0, bv1)];
    let top_edges = [
        model.add_edge(
            tv[0],
            tv[1],
            Curve::Nurbs(top_curves[0].clone()),
            top_doms[0],
        ),
        model.add_edge(
            tv[1],
            tv[2],
            Curve::Nurbs(top_curves[1].clone()),
            top_doms[1],
        ),
        model.add_edge(
            tv[3],
            tv[2],
            Curve::Nurbs(top_curves[2].clone()),
            top_doms[2],
        ),
        model.add_edge(
            tv[0],
            tv[3],
            Curve::Nurbs(top_curves[3].clone()),
            top_doms[3],
        ),
    ];
    let bot_edges = [
        model.add_edge(
            bv[0],
            bv[1],
            Curve::Nurbs(bot_curves[0].clone()),
            bot_doms[0],
        ),
        model.add_edge(
            bv[1],
            bv[2],
            Curve::Nurbs(bot_curves[1].clone()),
            bot_doms[1],
        ),
        model.add_edge(
            bv[3],
            bv[2],
            Curve::Nurbs(bot_curves[2].clone()),
            bot_doms[2],
        ),
        model.add_edge(
            bv[0],
            bv[3],
            Curve::Nurbs(bot_curves[3].clone()),
            bot_doms[3],
        ),
    ];

    let mut pillars = Vec::with_capacity(4);
    for ((&v_bot, &p_bot), (&v_top, &p_top)) in
        bv.iter().zip(bp.iter()).zip(tv.iter().zip(tp.iter()))
    {
        let Some(p) = line_pillar_edge(&mut model, v_bot, p_bot, v_top, p_top) else {
            return Ok(None);
        };
        pillars.push(p);
    }

    let out_sense = face.sense;
    let top_coedges = quad_domain_coedges(top_edges, (tu0, tu1), (tv0, tv1));
    let bot_coedges = quad_domain_coedges(bot_edges, (bu0, bu1), (bv0, bv1));
    let _ = add_oriented_quad_face(&mut model, shell_id, top_ns, out_sense, &top_coedges)?;
    let _ = add_oriented_quad_face(&mut model, shell_id, bot_ns, !out_sense, &bot_coedges)?;

    for (k, &rev) in [false, false, true, true].iter().enumerate() {
        let (bc, tc) = if rev {
            (bot_curves[k].reverse(), top_curves[k].reverse())
        } else {
            (bot_curves[k].clone(), top_curves[k].clone())
        };
        let wall_surf = NurbsSurface::interpolate_g2(&[bc, tc], None, None, None, None)
            .map_err(BrepError::from)?;
        let (pe_start, plen_start) = pillars[k];
        let (pe_end, plen_end) = pillars[(k + 1) % 4];
        let wall_coedges = [
            (bot_edges[k], !rev, Some(wall_pcurve(bot_doms[k], 0.0, rev))),
            (
                pe_end,
                true,
                Some(Curve2d::Line {
                    origin: [1.0, 0.0],
                    dir: [0.0, 1.0 / plen_end],
                }),
            ),
            (top_edges[k], rev, Some(wall_pcurve(top_doms[k], 1.0, rev))),
            (
                pe_start,
                false,
                Some(Curve2d::Line {
                    origin: [0.0, 0.0],
                    dir: [0.0, 1.0 / plen_start],
                }),
            ),
        ];
        let _ = add_oriented_quad_face(&mut model, shell_id, wall_surf, out_sense, &wall_coedges)?;
    }

    let ks = KernelSolid::new(model, solid_id)?;
    if ks.validate().is_err() {
        return Ok(None);
    }
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Shell, &mut hist)?;
    Ok(Some((ks, hist)))
}

/// Thickens an open surface shell into a validated watertight closed solid.
pub fn kernel_thicken(
    target: &KernelSolid,
    spec: &ThickenSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !spec.thickness_mm.is_finite() || spec.thickness_mm.abs() <= 1e-12 {
        return Err(FeatureError::Kernel(BrepError::DegenerateTopology(
            format!(
                "thicken thickness_mm must be finite and non-zero, got {}",
                spec.thickness_mm
            ),
        )));
    }
    if !spec.tolerance_mm.is_finite() || spec.tolerance_mm <= 0.0 {
        return Err(FeatureError::Kernel(BrepError::DegenerateTopology(
            format!(
                "thicken tolerance_mm must be finite and positive, got {}",
                spec.tolerance_mm
            ),
        )));
    }
    if let Some(res) = try_thicken_full_domain_nurbs_face(target, spec, origin)? {
        return Ok(res);
    }
    let shell_faces = target.face_ids();
    if shell_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "thicken target surface has no faces".to_string(),
        ));
    }
    let mut work = target.model.clone();
    let solid_id = thicken_open_shell(
        &mut work,
        &shell_faces,
        spec.thickness_mm,
        spec.symmetric,
        spec.tolerance_mm,
    )?;
    let ks = KernelSolid::new(work, solid_id)?;
    ks.validate()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Shell, &mut hist)?;
    Ok((ks, hist))
}

/// Offsets a curved face (`Sphere`, `Cone`, `Torus`, or `Nurbs`) on `body` by `distance_mm`
/// via [`Surface::offset`], propagating foldback/spindle errors directly from `cadr-brep`.
pub fn kernel_offset_curved_face(
    body: &KernelSolid,
    history_chain: &[EvolutionHistory],
    face_id: FaceId,
    distance_mm: f64,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let face = body
        .model
        .faces
        .get(face_id)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {face_id:?}")))?;
    let signed_dist = if face.sense {
        distance_mm
    } else {
        -distance_mm
    };
    let offset_surf = face.surface.offset(signed_dist)?;
    let orig_kind = face.surface.kind();

    let (out_solid, mut hist) = match offset_surf {
        Surface::Sphere { center, radius, .. } if body.face_ids().len() == 1 => {
            let spec = SphereSpec {
                body: BodyId(0),
                center,
                radius,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_sphere(&spec, origin)?
        }
        Surface::Torus {
            center,
            axis,
            major_radius,
            minor_radius,
            ..
        } if body.face_ids().len() == 1 => {
            let spec = TorusSpec {
                body: BodyId(0),
                center,
                axis,
                major_radius,
                minor_radius,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_torus(&spec, origin)?
        }
        Surface::Cone {
            apex,
            axis,
            half_angle,
            ..
        } if body.face_ids().len() <= 3 => {
            let a_hat = normalize3(axis, "cone axis")?;
            let mut s_min = f64::INFINITY;
            let mut s_max = f64::NEG_INFINITY;
            for vid in body.vertex_ids() {
                let pt = vpt(&body.model, vid)?;
                let s = dot3(sub3(pt, apex), a_hat);
                s_min = s_min.min(s);
                s_max = s_max.max(s);
            }
            if !s_min.is_finite() || !s_max.is_finite() || s_max - s_min <= 1e-6 {
                return Err(FeatureError::NonManifold(
                    "conical face has degenerate axial span".to_string(),
                ));
            }
            let tan_a = half_angle.tan();
            let r_lo = (s_min * tan_a).max(0.0);
            let r_hi = (s_max * tan_a).max(0.0);
            let base_center = add3(apex, scale3(a_hat, s_min));
            let spec = ConeSpec {
                body: BodyId(0),
                base_center,
                axis: a_hat,
                bottom_radius: r_lo,
                top_radius: r_hi,
                height: s_max - s_min,
                role: crate::spec::BodyRole::Solid,
            };
            kernel_cone(&spec, origin)?
        }
        Surface::Nurbs(ns) if body.validate().is_err() => build_open_nurbs_face_solid(ns, origin)?,
        _ => {
            let mut work = body.model.clone();
            let delta_sid = thicken_open_shell(&mut work, &[face_id], distance_mm, false, 1e-2)?;
            let delta_ks = KernelSolid::new(work, delta_sid)?;
            let bool_op = if distance_mm > 0.0 {
                BooleanOp::Union
            } else {
                BooleanOp::Difference
            };
            kernel_boolean(body, &delta_ks, bool_op)?
        }
    };

    // Map the original curved face to the surviving curved face(s) in `out_solid`.
    let matching_faces: Vec<FaceId> = out_solid
        .face_ids()
        .into_iter()
        .filter(|&fid| out_solid.face_surface_kind(fid).ok() == Some(orig_kind))
        .collect();
    if !matching_faces.is_empty() {
        let src_tag = TopoTag::from_face(0, face_id);
        let mut updated = false;
        for fe in &mut hist.faces {
            if fe.source == src_tag {
                fe.kind = EvolutionKind::Modified;
                fe.results = matching_faces.clone();
                updated = true;
            }
        }
        if !updated {
            hist.push_face(FaceEvolution {
                source: src_tag,
                kind: EvolutionKind::Modified,
                results: matching_faces,
                signature: None,
            });
        }
    }

    enrich_step_history(
        Some((body, history_chain)),
        None,
        &out_solid,
        origin,
        HistoryRoleKind::DirectEdit,
        &mut hist,
    )?;
    if body.validate().is_ok() {
        out_solid.validate()?;
    }
    Ok((out_solid, hist))
}
