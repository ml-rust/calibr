//! Tolerant vendor STEP healing: micro-edge collapse, sliver filtering, pcurve repair, and sewing.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, TAU};

use cadr::brep::{
    BrepError, BrepModel, CoEdgeId, Curve, Curve2d, DEFAULT_EXACT_TOL, EdgeId, FaceId, LoopId,
    SewConfig, ShellId, SolidId, Surface, sew_faces, unwrap_periodic_uv_sequence,
};
use cadr::nurbs::{NurbsCurve2d, basis_funs, find_span};

use crate::error::StepError;
use crate::math::{cross3, dot3, norm3, sub3};
use crate::model::StepImportConfig;

const EDGE_CHECK_SAMPLES: usize = 17;
const LINE_UV_FIT_TOL: f64 = 1e-10;

type BuiltPcurve = (CoEdgeId, EdgeId, bool, (f64, f64), Curve2d);

/// Summary produced by [`heal_imported_faces`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HealResult {
    /// Closed manifold solids produced or validated during healing.
    pub solids: Vec<SolidId>,
    /// Open or unclosed surface shells preserved as repairable open surfaces.
    pub open_shells: Vec<ShellId>,
    /// Count of duplicate or gapped vertices merged during sewing.
    pub merged_vertices: usize,
    /// Count of duplicate or gapped edges merged during sewing.
    pub merged_edges: usize,
    /// Count of edges split at T-junctions during sewing.
    pub split_edges: usize,
    /// Count of faces flipped for coherent shell orientation.
    pub flipped_faces: usize,
    /// Count of degenerate or sliver faces removed.
    pub removed_slivers: usize,
    /// Count of missing or inconsistent 2D pcurves rebuilt.
    pub repaired_pcurves: usize,
    /// Non-fatal warnings explaining open shells or repaired vendor geometry.
    pub warnings: Vec<String>,
}

/// Runs tolerant vendor healing over `faces` inside `model` according to `cfg`.
///
/// Steps:
/// 1. Collapses micro-edges below `min_tolerance_mm` inside face loops.
/// 2. Removes degenerate planar/loop sliver faces (`area < cfg.sliver_area_tol_mm2`).
/// 3. Repairs or re-projects missing/inconsistent 2D pcurves onto analytic and NURBS surfaces,
///    preserving periodic UV continuity across seam and pole edges.
/// 4. Filters curved sliver faces whose surface area falls below `cfg.sliver_area_tol_mm2`.
/// 5. Sews faces into closed solids via `cadr::brep::sew_faces` and validates vertex-edge-face
///    tolerances via `model.validate_tolerances`, preserving unclosed components in
///    [`HealResult::open_shells`].
pub fn heal_imported_faces(
    model: &mut BrepModel,
    faces: &[FaceId],
    cfg: &StepImportConfig,
) -> Result<HealResult, StepError> {
    let mut result = HealResult::default();
    if faces.is_empty() {
        return Ok(result);
    }

    let unit_from_mm = cfg.target_unit.from_mm_scale();
    let min_tol = (cfg.min_tolerance_mm * unit_from_mm).max(DEFAULT_EXACT_TOL);
    let max_tol = (cfg.sew_max_tolerance_mm * unit_from_mm).max(min_tol);
    let area_tol = (cfg.sliver_area_tol_mm2 * unit_from_mm * unit_from_mm).max(1e-18);

    let mut surviving: Vec<FaceId> = Vec::with_capacity(faces.len());
    let mut collapsed_any_edge = false;

    if cfg.heal {
        for &fid in faces {
            if !model.faces.contains(fid) {
                continue;
            }
            if collapse_face_micro_edges(model, fid, min_tol)? {
                collapsed_any_edge = true;
            }
            if cfg.remove_slivers && is_planar_or_degenerate_sliver(model, fid, area_tol)? {
                remove_face_from_model(model, fid)?;
                result.removed_slivers += 1;
                continue;
            }
            result.repaired_pcurves += repair_face_pcurves(model, fid, max_tol)?;
            if cfg.remove_slivers && is_curved_sliver(model, fid, area_tol)? {
                remove_face_from_model(model, fid)?;
                result.removed_slivers += 1;
                continue;
            }
            surviving.push(fid);
        }
    } else {
        for &fid in faces {
            if model.faces.contains(fid) {
                result.repaired_pcurves += repair_face_pcurves(model, fid, max_tol)?;
                surviving.push(fid);
            }
        }
    }

    if result.removed_slivers > 0 {
        result.warnings.push(format!(
            "removed {} degenerate/sliver face(s) below area tolerance {:.3e}",
            result.removed_slivers, cfg.sliver_area_tol_mm2
        ));
    }

    if surviving.is_empty() {
        result.warnings.push(
            "no non-degenerate faces survived healing; body produced no geometry".to_string(),
        );
        return Ok(result);
    }

    if !cfg.heal {
        let shell_id = attach_faces_to_open_shell(model, &surviving)?;
        result.open_shells.push(shell_id);
        result.warnings.push(
            "healing disabled and input shell was not a closed manifold solid; imported as open surface"
                .to_string(),
        );
        return Ok(result);
    }

    sync_surviving_tolerances(model, &surviving, max_tol)?;

    // Fast path: if all surviving faces already belong to a single closed solid that passes
    // manifold, Euler, and tolerance checks cleanly without repairs needed, preserve it directly.
    if !collapsed_any_edge
        && result.removed_slivers == 0
        && let Some(existing_solid) = check_existing_clean_solid(model, &surviving)
    {
        result.solids.push(existing_solid);
        return Ok(result);
    }

    let sew_cfg = SewConfig {
        max_tolerance: max_tol,
        min_tolerance: min_tol,
        allow_flip_normals: true,
        split_t_junctions: true,
        sample_count: EDGE_CHECK_SAMPLES,
        origin_feature: None,
    };

    match sew_faces(model, &surviving, &sew_cfg) {
        Ok(rep) => {
            result.merged_vertices = rep.merged_vertices;
            result.merged_edges = rep.merged_edges;
            result.split_edges = rep.split_edges;
            result.flipped_faces = rep.flipped_faces;

            for solid_id in rep.solids {
                if let Err(err) = model.validate_tolerances(solid_id) {
                    result.warnings.push(format!(
                        "solid {solid_id:?} tolerance validation warning: {err}"
                    ));
                }
                result.solids.push(solid_id);
            }

            if !rep.open_shells.is_empty() {
                result.warnings.push(format!(
                    "preserved {} open/unclosed shell(s) ({} free edge(s), {} non-manifold edge(s))",
                    rep.open_shells.len(),
                    rep.free_edges.len(),
                    rep.non_manifold_edges.len()
                ));
                result.open_shells.extend(rep.open_shells);
            }
        }
        Err(err) => {
            let shell_id = attach_faces_to_open_shell(model, &surviving)?;
            result.open_shells.push(shell_id);
            result.warnings.push(format!(
                "sewing could not close shell ({err}); preserved as open surface"
            ));
        }
    }

    Ok(result)
}

fn check_existing_clean_solid(model: &BrepModel, faces: &[FaceId]) -> Option<SolidId> {
    let first_fid = *faces.first()?;
    let shell_id = model.faces.get(first_fid)?.shell;
    let shell = model.shells.get(shell_id)?;
    let solid_id = shell.solid;
    let solid = model.solids.get(solid_id)?;
    if solid.outer_shell != shell_id && !solid.inner_shells.contains(&shell_id) {
        return None;
    }

    let mut solid_faces = BTreeSet::new();
    for sh_id in std::iter::once(solid.outer_shell).chain(solid.inner_shells.iter().copied()) {
        let sh = model.shells.get(sh_id)?;
        solid_faces.extend(sh.faces.iter().copied());
    }
    let given_set: BTreeSet<FaceId> = faces.iter().copied().collect();
    if solid_faces != given_set {
        return None;
    }

    if model.check_manifold_and_euler(solid_id).is_ok()
        && model.validate_tolerances(solid_id).is_ok()
    {
        Some(solid_id)
    } else {
        None
    }
}

fn attach_faces_to_open_shell(
    model: &mut BrepModel,
    faces: &[FaceId],
) -> Result<ShellId, StepError> {
    let (tmp_solid, shell_id) = model.create_solid_shell();
    model.solids.remove(tmp_solid);
    if let Some(sh) = model.shells.get_mut(shell_id) {
        sh.faces = faces.to_vec();
    }
    for &fid in faces {
        if let Some(f) = model.faces.get_mut(fid) {
            f.shell = shell_id;
        }
    }
    Ok(shell_id)
}

fn collapse_face_micro_edges(
    model: &mut BrepModel,
    fid: FaceId,
    min_tol: f64,
) -> Result<bool, StepError> {
    let (outer_loop, inner_loops) = {
        let f = model
            .faces
            .get(fid)
            .ok_or_else(|| StepError::InvalidEntity {
                id: 0,
                message: format!("missing face {fid:?}"),
            })?;
        (f.outer_loop, f.inner_loops.clone())
    };
    let mut any_collapsed = false;
    for lid in std::iter::once(outer_loop).chain(inner_loops) {
        if collapse_loop_micro_edges(model, lid, min_tol)? {
            any_collapsed = true;
        }
    }
    Ok(any_collapsed)
}

fn collapse_loop_micro_edges(
    model: &mut BrepModel,
    lid: LoopId,
    min_tol: f64,
) -> Result<bool, StepError> {
    let mut collapsed = false;
    loop {
        let ces = model.loop_coedges(lid)?;
        if ces.len() <= 1 {
            break;
        }
        let all_lines = ces.iter().all(|&ce_id| {
            model
                .coedges
                .get(ce_id)
                .and_then(|ce| model.edges.get(ce.edge))
                .is_some_and(|e| matches!(e.curve, Curve::Line { .. }))
        });
        if all_lines && ces.len() <= 3 {
            break;
        }

        let mut target_ce: Option<CoEdgeId> = None;
        for &ce_id in &ces {
            let Some(ce) = model.coedges.get(ce_id) else {
                continue;
            };
            let Some(edge) = model.edges.get(ce.edge) else {
                continue;
            };
            let p0 = model
                .vertices
                .get(edge.start)
                .map(|v| v.point)
                .unwrap_or([0.0; 3]);
            let p1 = model
                .vertices
                .get(edge.end)
                .map(|v| v.point)
                .unwrap_or([0.0; 3]);
            let chord = norm3(sub3(p1, p0));
            let is_zero_line = matches!(edge.curve, Curve::Line { .. })
                && (edge.start == edge.end || chord < min_tol);
            let is_micro_open =
                edge.start != edge.end && chord < min_tol && is_short_curve(edge, min_tol);
            if is_zero_line || is_micro_open {
                target_ce = Some(ce_id);
                break;
            }
        }

        let Some(ce_id) = target_ce else {
            break;
        };

        let (eid, sense, prev_ce, next_ce) = {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            (ce.edge, ce.sense, ce.prev, ce.next)
        };
        let (v_keep, v_drop) = {
            let e = model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            if sense {
                (e.start, e.end)
            } else {
                (e.end, e.start)
            }
        };

        if v_keep != v_drop {
            let p_keep =
                model.vertices.get(v_keep).map(|v| v.point).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing vertex {v_keep:?}"))
                })?;
            let p_drop =
                model.vertices.get(v_drop).map(|v| v.point).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing vertex {v_drop:?}"))
                })?;
            let gap = norm3(sub3(p_drop, p_keep));
            let req_tol = model
                .vertex_tolerance(v_keep)
                .max(model.vertex_tolerance(v_drop))
                .max(gap);
            model.set_vertex_tolerance(v_keep, req_tol)?;

            if let Some(nce) = model.coedges.get(next_ce) {
                let next_eid = nce.edge;
                let next_sense = nce.sense;
                let mut changed = false;
                if let Some(ne) = model.edges.get_mut(next_eid) {
                    if (next_sense || ne.start == ne.end) && ne.start == v_drop {
                        ne.start = v_keep;
                        changed = true;
                    }
                    if (!next_sense || ne.start == ne.end) && ne.end == v_drop {
                        ne.end = v_keep;
                        changed = true;
                    }
                }
                if changed
                    && let Some((s_vid, e_vid, is_line)) = model
                        .edges
                        .get(next_eid)
                        .map(|ne| (ne.start, ne.end, matches!(ne.curve, Curve::Line { .. })))
                    && is_line
                    && s_vid != e_vid
                {
                    let ps = model.vertices.get(s_vid).map(|v| v.point);
                    let pe = model.vertices.get(e_vid).map(|v| v.point);
                    if let (Some(ps), Some(pe)) = (ps, pe) {
                        let d = sub3(pe, ps);
                        let len = norm3(d);
                        if len > 1e-15
                            && let Ok(new_line) = Curve::line(ps, d)
                            && let Some(ne) = model.edges.get_mut(next_eid)
                        {
                            ne.curve = new_line;
                            ne.t_range = (0.0, len);
                        }
                    }
                }
            }
        }

        if let Some(pce) = model.coedges.get_mut(prev_ce) {
            pce.next = next_ce;
        }
        if let Some(nce) = model.coedges.get_mut(next_ce) {
            nce.prev = prev_ce;
        }
        if let Some(lp) = model.loops.get_mut(lid)
            && lp.coedge == ce_id
        {
            lp.coedge = next_ce;
        }
        model.unlink_radial(ce_id)?;
        model.coedges.remove(ce_id);
        if model.edge_coedges(eid)?.is_empty() {
            model.edges.remove(eid);
        }
        collapsed = true;
    }
    Ok(collapsed)
}

fn is_short_curve(edge: &cadr::brep::Edge, min_tol: f64) -> bool {
    let t_mid = 0.5 * (edge.t_range.0 + edge.t_range.1);
    let Ok(p0) = edge.curve.try_eval(edge.t_range.0) else {
        return true;
    };
    let Ok(pm) = edge.curve.try_eval(t_mid) else {
        return true;
    };
    let Ok(p1) = edge.curve.try_eval(edge.t_range.1) else {
        return true;
    };
    norm3(sub3(pm, p0)) + norm3(sub3(p1, pm)) < 2.0 * min_tol
}

fn is_planar_or_degenerate_sliver(
    model: &BrepModel,
    fid: FaceId,
    area_tol: f64,
) -> Result<bool, StepError> {
    let face = model
        .faces
        .get(fid)
        .ok_or_else(|| StepError::InvalidEntity {
            id: 0,
            message: format!("missing face {fid:?}"),
        })?;

    let outer_ces = model.loop_coedges(face.outer_loop)?;
    if outer_ces.is_empty() {
        return Ok(true);
    }

    let mut all_lines = true;
    for &ce_id in &outer_ces {
        let Some(ce) = model.coedges.get(ce_id) else {
            return Ok(true);
        };
        let Some(e) = model.edges.get(ce.edge) else {
            return Ok(true);
        };
        if !e.t_range.0.is_finite() || !e.t_range.1.is_finite() || e.t_range.0 >= e.t_range.1 {
            return Ok(true);
        }
        if !matches!(e.curve, Curve::Line { .. }) {
            all_lines = false;
        } else if e.start == e.end {
            return Ok(true);
        }
    }

    if all_lines && outer_ces.len() < 3 {
        return Ok(true);
    }

    if let Surface::Plane { normal, .. } = face.surface {
        let outer_area = sample_loop_3d_area(model, &outer_ces, normal)?;
        let mut net_area = outer_area.abs();
        for &in_lid in &face.inner_loops {
            let in_ces = model.loop_coedges(in_lid)?;
            let in_area = sample_loop_3d_area(model, &in_ces, normal)?;
            net_area -= in_area.abs();
        }
        if !net_area.is_finite() || net_area < area_tol {
            return Ok(true);
        }
    } else {
        // Detect zero-length collapsed edge loops on curved surfaces too.
        let perim = loop_3d_perimeter(model, &outer_ces)?;
        if !perim.is_finite() || perim * perim < area_tol {
            return Ok(true);
        }
    }

    Ok(false)
}

fn is_curved_sliver(model: &BrepModel, fid: FaceId, area_tol: f64) -> Result<bool, StepError> {
    let face = model
        .faces
        .get(fid)
        .ok_or_else(|| StepError::InvalidEntity {
            id: 0,
            message: format!("missing face {fid:?}"),
        })?;
    if matches!(face.surface, Surface::Plane { .. }) {
        return Ok(false);
    }
    let outer_ces = model.loop_coedges(face.outer_loop)?;
    let uv_pts = sample_loop_uv_pts(model, &outer_ces)?;
    if uv_pts.len() < 3 {
        return Ok(true);
    }
    let mut uv_area = 0.0_f64;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let n = uv_pts.len();
    for i in 0..n {
        let a = uv_pts[i];
        let b = uv_pts[(i + 1) % n];
        uv_area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
        u_min = u_min.min(a[0]);
        u_max = u_max.max(a[0]);
        v_min = v_min.min(a[1]);
        v_max = v_max.max(a[1]);
    }
    let uv_abs = uv_area.abs();
    if !uv_abs.is_finite() || uv_abs < 1e-14 {
        return Ok(true);
    }
    let mut max_jac = 0.0_f64;
    for fu in [0.25, 0.5, 0.75] {
        let u = u_min + fu * (u_max - u_min);
        for fv in [0.25, 0.5, 0.75] {
            let v = v_min + fv * (v_max - v_min);
            if let Ok(ders) = face.surface.derivatives(u, v) {
                let jac = norm3(cross3(ders.du, ders.dv));
                if jac.is_finite() {
                    max_jac = max_jac.max(jac);
                }
            }
        }
    }
    if max_jac <= 0.0 {
        return Ok(false);
    }
    let est_area = uv_abs * max_jac;
    Ok(est_area.is_finite() && est_area < area_tol)
}

fn sample_loop_3d_area(
    model: &BrepModel,
    ces: &[CoEdgeId],
    plane_normal: [f64; 3],
) -> Result<f64, StepError> {
    let mut pts = Vec::new();
    for &ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let n_sub = if matches!(edge.curve, Curve::Line { .. }) {
            1usize
        } else {
            16usize
        };
        let (t0, t1) = edge.t_range;
        for k in 0..n_sub {
            let frac = (k as f64) / (n_sub as f64);
            let t = if ce.sense {
                t0 + frac * (t1 - t0)
            } else {
                t1 - frac * (t1 - t0)
            };
            let p = edge.curve.try_eval(clamp_curve_t(&edge.curve, t))?;
            pts.push(p);
        }
    }
    if pts.len() < 3 {
        return Ok(0.0);
    }
    let origin = pts[0];
    let mut sum = [0.0; 3];
    for i in 1..(pts.len() - 1) {
        let a = sub3(pts[i], origin);
        let b = sub3(pts[i + 1], origin);
        let c = cross3(a, b);
        sum = [sum[0] + c[0], sum[1] + c[1], sum[2] + c[2]];
    }
    Ok(0.5 * dot3(sum, plane_normal))
}

fn loop_3d_perimeter(model: &BrepModel, ces: &[CoEdgeId]) -> Result<f64, StepError> {
    let mut perim = 0.0_f64;
    for &ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let (t0, t1) = edge.t_range;
        let n_sub = if matches!(edge.curve, Curve::Line { .. }) {
            1usize
        } else {
            8usize
        };
        let mut prev = edge.curve.try_eval(clamp_curve_t(&edge.curve, t0))?;
        for k in 1..=n_sub {
            let t = t0 + (t1 - t0) * ((k as f64) / (n_sub as f64));
            let cur = edge.curve.try_eval(clamp_curve_t(&edge.curve, t))?;
            perim += norm3(sub3(cur, prev));
            prev = cur;
        }
    }
    Ok(perim)
}

fn sample_loop_uv_pts(model: &BrepModel, ces: &[CoEdgeId]) -> Result<Vec<[f64; 2]>, StepError> {
    let mut pts = Vec::new();
    for &ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let (t0, t1) = edge.t_range;
        let n_sub = match &ce.pcurve {
            Some(Curve2d::Line { .. }) => 2usize,
            Some(_) => 16usize,
            None => return Ok(Vec::new()),
        };
        for k in 0..=n_sub {
            let frac = (k as f64) / (n_sub as f64);
            let t = if k == n_sub {
                if ce.sense { t1 } else { t0 }
            } else if ce.sense {
                t0 + frac * (t1 - t0)
            } else {
                t1 - frac * (t1 - t0)
            };
            if let Some(pc) = &ce.pcurve
                && let Ok(uv) = pc.eval(clamp_curve2d_t(pc, t))
            {
                pts.push(uv);
            }
        }
    }
    Ok(pts)
}

fn remove_face_from_model(model: &mut BrepModel, fid: FaceId) -> Result<(), StepError> {
    let Some((outer_loop, inner_loops, shell_id)) = model
        .faces
        .get(fid)
        .map(|f| (f.outer_loop, f.inner_loops.clone(), f.shell))
    else {
        return Ok(());
    };
    for lid in std::iter::once(outer_loop).chain(inner_loops) {
        if let Ok(ces) = model.loop_coedges(lid) {
            for ce_id in ces {
                let eid = model.coedges.get(ce_id).map(|ce| ce.edge);
                let _ = model.unlink_radial(ce_id);
                model.coedges.remove(ce_id);
                if let Some(eid) = eid
                    && model.edge_coedges(eid).is_ok_and(|ring| ring.is_empty())
                {
                    model.edges.remove(eid);
                }
            }
        }
        model.loops.remove(lid);
    }
    if let Some(sh) = model.shells.get_mut(shell_id) {
        sh.faces.retain(|&id| id != fid);
    }
    model.faces.remove(fid);
    Ok(())
}

fn repair_face_pcurves(
    model: &mut BrepModel,
    fid: FaceId,
    max_tol: f64,
) -> Result<usize, StepError> {
    let (surface, face_sense, outer_loop, inner_loops) = {
        let face = model
            .faces
            .get(fid)
            .ok_or_else(|| StepError::InvalidEntity {
                id: 0,
                message: format!("missing face {fid:?}"),
            })?;
        (
            face.surface.clone(),
            face.sense,
            face.outer_loop,
            face.inner_loops.clone(),
        )
    };

    let mut repaired = 0usize;
    for lid in std::iter::once(outer_loop).chain(inner_loops) {
        repaired += repair_loop_pcurves(model, &surface, face_sense, lid, max_tol)?;
    }
    Ok(repaired)
}

fn repair_loop_pcurves(
    model: &mut BrepModel,
    surface: &Surface,
    face_sense: bool,
    lid: LoopId,
    max_tol: f64,
) -> Result<usize, StepError> {
    let ces = model.loop_coedges(lid)?;
    if matches!(surface, Surface::Plane { .. }) {
        let mut repaired = 0usize;
        for ce_id in ces {
            let (edge_id, pc_opt) = {
                let ce = model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                (ce.edge, ce.pcurve.clone())
            };
            let Some(pc) = pc_opt else {
                continue;
            };
            let edge = model
                .edges
                .get(edge_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {edge_id:?}")))?;
            let e_tol = model.edge_tolerance(edge_id).max(max_tol).max(1e-7);
            if !pcurve_matches_edge_3d(surface, &edge.curve, edge.t_range, &pc, e_tol)? {
                if let Some(ce_mut) = model.coedges.get_mut(ce_id) {
                    ce_mut.pcurve = None;
                }
                repaired += 1;
            }
        }
        return Ok(repaired);
    }

    if existing_loop_pcurves_valid(model, surface, &ces, max_tol)? {
        return Ok(0);
    }

    let closed_nurbs = nurbs_seam_periodicity(surface);
    let mut built_pcs: Vec<BuiltPcurve> = Vec::with_capacity(ces.len());
    let mut prev_end_uv: Option<[f64; 2]> = None;

    for &ce_id in &ces {
        let (eid, sense) = {
            let ce = model
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            (ce.edge, ce.sense)
        };
        let (curve, t_range) = {
            let edge = model
                .edges
                .get(eid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
            (edge.curve.clone(), edge.t_range)
        };
        let pc =
            rebuild_pcurve_on_surface(surface, &curve, t_range, sense, prev_end_uv, closed_nurbs)?;
        let t_exit = if sense { t_range.1 } else { t_range.0 };
        prev_end_uv = Some(pc.eval(clamp_curve2d_t(&pc, t_exit))?);
        built_pcs.push((ce_id, eid, sense, t_range, pc));
    }

    fix_seam_uv_collapse(surface, face_sense, closed_nurbs, &mut built_pcs)?;

    let mut repaired = 0usize;
    for (ce_id, _, _, _, new_pc) in built_pcs {
        if let Some(ce_mut) = model.coedges.get_mut(ce_id) {
            if ce_mut.pcurve.as_ref() != Some(&new_pc) {
                repaired += 1;
            }
            ce_mut.pcurve = Some(new_pc);
        }
    }
    Ok(repaired)
}

fn existing_loop_pcurves_valid(
    model: &BrepModel,
    surface: &Surface,
    ces: &[CoEdgeId],
    max_tol: f64,
) -> Result<bool, StepError> {
    let mut prev_end: Option<[f64; 2]> = None;
    let mut uv_min = [f64::INFINITY; 2];
    let mut uv_max = [f64::NEG_INFINITY; 2];

    for &ce_id in ces {
        let ce = model
            .coedges
            .get(ce_id)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
        let Some(pc) = &ce.pcurve else {
            return Ok(false);
        };
        let edge = model
            .edges
            .get(ce.edge)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {:?}", ce.edge)))?;
        let e_tol = model.edge_tolerance(ce.edge).max(max_tol).max(1e-7);
        if !pcurve_matches_edge_3d(surface, &edge.curve, edge.t_range, pc, e_tol)? {
            return Ok(false);
        }

        let (t0, t1) = edge.t_range;
        let (t_entry, t_exit) = if ce.sense { (t0, t1) } else { (t1, t0) };
        let uv_s = pc.eval(clamp_curve2d_t(pc, t_entry))?;
        let uv_e = pc.eval(clamp_curve2d_t(pc, t_exit))?;
        if let Some(pe) = prev_end {
            let jump = (uv_s[0] - pe[0]).hypot(uv_s[1] - pe[1]);
            let pole_jump = is_singular_uv(surface, pe) && is_singular_uv(surface, uv_s);
            if jump > 1e-5 && !pole_jump {
                return Ok(false);
            }
        }
        uv_min[0] = uv_min[0].min(uv_s[0]).min(uv_e[0]);
        uv_max[0] = uv_max[0].max(uv_s[0]).max(uv_e[0]);
        uv_min[1] = uv_min[1].min(uv_s[1]).min(uv_e[1]);
        uv_max[1] = uv_max[1].max(uv_s[1]).max(uv_e[1]);
        prev_end = Some(uv_e);
    }

    Ok((uv_max[0] - uv_min[0]) > 1e-8 && (uv_max[1] - uv_min[1]) > 1e-8)
}

fn pcurve_matches_edge_3d(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    pc: &Curve2d,
    tol: f64,
) -> Result<bool, StepError> {
    if let Curve2d::Nurbs(nc2) = pc {
        let (d0, d1) = nc2.domain();
        if t_range.0 < d0 - 1e-10 || t_range.1 > d1 + 1e-10 {
            return Ok(false);
        }
    }
    let (t0, t1) = t_range;
    for k in 0..EDGE_CHECK_SAMPLES {
        let frac = (k as f64) / ((EDGE_CHECK_SAMPLES - 1) as f64);
        let t = if k + 1 == EDGE_CHECK_SAMPLES {
            t1
        } else {
            t0 + frac * (t1 - t0)
        };
        let Ok(uv) = pc.eval(clamp_curve2d_t(pc, t)) else {
            return Ok(false);
        };
        let Ok(p_surf) = surface.try_eval(uv[0], uv[1]) else {
            return Ok(false);
        };
        let p_edge = curve.try_eval(clamp_curve_t(curve, t))?;
        if norm3(sub3(p_surf, p_edge)) > tol {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy)]
struct NurbsClosedInfo {
    closed_u: bool,
    closed_v: bool,
    u_dom: (f64, f64),
    v_dom: (f64, f64),
}

fn nurbs_seam_periodicity(surface: &Surface) -> Option<NurbsClosedInfo> {
    let Surface::Nurbs(ns) = surface else {
        return None;
    };
    let u_dom = ns.domain_u();
    let v_dom = ns.domain_v();
    let mut closed_u = true;
    for k in 0..=4 {
        let v = v_dom.0 + (v_dom.1 - v_dom.0) * ((k as f64) / 4.0);
        let Ok(p0) = ns.eval(u_dom.0, v) else {
            closed_u = false;
            break;
        };
        let Ok(p1) = ns.eval(u_dom.1, v) else {
            closed_u = false;
            break;
        };
        if norm3(sub3(p1, p0)) > 1e-6 {
            closed_u = false;
            break;
        }
    }
    let mut closed_v = true;
    for k in 0..=4 {
        let u = u_dom.0 + (u_dom.1 - u_dom.0) * ((k as f64) / 4.0);
        let Ok(p0) = ns.eval(u, v_dom.0) else {
            closed_v = false;
            break;
        };
        let Ok(p1) = ns.eval(u, v_dom.1) else {
            closed_v = false;
            break;
        };
        if norm3(sub3(p1, p0)) > 1e-6 {
            closed_v = false;
            break;
        }
    }
    if closed_u || closed_v {
        Some(NurbsClosedInfo {
            closed_u,
            closed_v,
            u_dom,
            v_dom,
        })
    } else {
        None
    }
}

fn rebuild_pcurve_on_surface(
    surface: &Surface,
    curve: &Curve,
    t_range: (f64, f64),
    entry_sense: bool,
    prev_end_uv: Option<[f64; 2]>,
    closed_nurbs: Option<NurbsClosedInfo>,
) -> Result<Curve2d, StepError> {
    let (t0, t1) = t_range;
    if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
        return Err(StepError::Healing(format!(
            "invalid edge parameter range {t_range:?} while rebuilding pcurve"
        )));
    }

    let (per_u, per_v) = surface_periodicity(surface);
    let mut n_samples = match curve {
        Curve::Line { .. } => 9usize,
        Curve::Circle { .. } | Curve::Ellipse { .. } => 33usize,
        Curve::Nurbs(nc) => (nc.num_control_points() * 2 + 1).clamp(17, 65),
    };

    for _attempt in 0..3 {
        let mut ts = Vec::with_capacity(n_samples);
        let mut uvs = Vec::with_capacity(n_samples);
        let mut surf_pts = Vec::with_capacity(n_samples);

        for k in 0..n_samples {
            let frac = (k as f64) / ((n_samples - 1) as f64);
            let t = if k + 1 == n_samples {
                t1
            } else {
                t0 + frac * (t1 - t0)
            };
            ts.push(t);
            let p3 = curve.try_eval(clamp_curve_t(curve, t))?;
            let mut uv = project_singular_aware(surface, curve, t, t_range, p3)?;
            if let Some(info) = closed_nurbs
                && let Some(prev) = uvs.last().copied()
            {
                uv = unwrap_closed_nurbs_uv(surface, p3, uv, prev, info);
            }
            let q3 = surface.try_eval(uv[0], uv[1])?;
            surf_pts.push(q3);
            uvs.push(uv);
        }

        unwrap_periodic_uv_sequence(surface, &mut uvs);

        // Align entry UV of this coedge with `prev_end_uv` modulo periodic seams.
        if let Some(prev) = prev_end_uv {
            let uv_entry = if entry_sense {
                uvs[0]
            } else {
                uvs[n_samples - 1]
            };
            let at_pole = is_singular_uv(surface, prev) && is_singular_uv(surface, uv_entry);
            if !at_pole {
                let mut du = if per_u {
                    wrap_near(uv_entry[0], prev[0]) - uv_entry[0]
                } else {
                    0.0
                };
                let mut dv = if per_v {
                    wrap_near(uv_entry[1], prev[1]) - uv_entry[1]
                } else {
                    0.0
                };

                if let Some(info) = closed_nurbs {
                    if info.closed_u {
                        let u_mid = 0.5 * (info.u_dom.0 + info.u_dom.1);
                        let u_span = info.u_dom.1 - info.u_dom.0;
                        if (uv_entry[0] - prev[0]).abs() > 0.5 * u_span {
                            let target_u = if prev[0] > u_mid {
                                info.u_dom.1
                            } else {
                                info.u_dom.0
                            };
                            let cand_du = target_u - uv_entry[0];
                            if uvs.iter().zip(surf_pts.iter()).all(|(&uv, &q_ref)| {
                                surface
                                    .try_eval(uv[0] + cand_du, uv[1])
                                    .is_ok_and(|q| norm3(sub3(q, q_ref)) <= 1e-6)
                            }) {
                                du = cand_du;
                            }
                        }
                    }
                    if info.closed_v {
                        let v_mid = 0.5 * (info.v_dom.0 + info.v_dom.1);
                        let v_span = info.v_dom.1 - info.v_dom.0;
                        if (uv_entry[1] - prev[1]).abs() > 0.5 * v_span {
                            let target_v = if prev[1] > v_mid {
                                info.v_dom.1
                            } else {
                                info.v_dom.0
                            };
                            let cand_dv = target_v - uv_entry[1];
                            if uvs.iter().zip(surf_pts.iter()).all(|(&uv, &q_ref)| {
                                surface
                                    .try_eval(uv[0], uv[1] + cand_dv)
                                    .is_ok_and(|q| norm3(sub3(q, q_ref)) <= 1e-6)
                            }) {
                                dv = cand_dv;
                            }
                        }
                    }
                }

                if du.abs() > 1e-9 || dv.abs() > 1e-9 {
                    for uv in &mut uvs {
                        uv[0] += du;
                        uv[1] += dv;
                    }
                }
            }
        }

        // Fast exact check for straight UV lines (circles on cylinders/cones, meridians, seams).
        let dt = t1 - t0;
        let du_dt = (uvs[n_samples - 1][0] - uvs[0][0]) / dt;
        let dv_dt = (uvs[n_samples - 1][1] - uvs[0][1]) / dt;
        if du_dt.hypot(dv_dt) > 1e-14 {
            let o2 = [uvs[0][0] - t0 * du_dt, uvs[0][1] - t0 * dv_dt];
            let d2 = [du_dt, dv_dt];
            let mut line_ok = true;
            for (k, &t) in ts.iter().enumerate() {
                let pred = [o2[0] + t * d2[0], o2[1] + t * d2[1]];
                if (pred[0] - uvs[k][0]).hypot(pred[1] - uvs[k][1]) > LINE_UV_FIT_TOL {
                    line_ok = false;
                    break;
                }
            }
            if line_ok {
                let cand = Curve2d::Line {
                    origin: o2,
                    dir: d2,
                };
                if max_proj_pcurve_err(surface, curve, &cand, &ts, &surf_pts)? <= 1e-9 {
                    return Ok(cand);
                }
            }
        }

        let deg = 3usize.min(n_samples - 1);
        let nc2 = interpolate_pcurve_2d(&uvs, &ts, deg)?;
        let cand = Curve2d::Nurbs(nc2);
        let max_err = max_proj_pcurve_err(surface, curve, &cand, &ts, &surf_pts)?;
        if max_err <= 1e-10 || n_samples >= 129 {
            return Ok(cand);
        }
        n_samples = (n_samples * 2 - 1).min(129);
    }

    Err(StepError::Healing(
        "failed to synchronize 2D pcurve onto surface".to_string(),
    ))
}

fn unwrap_closed_nurbs_uv(
    surface: &Surface,
    target_p3: [f64; 3],
    mut uv: [f64; 2],
    prev: [f64; 2],
    info: NurbsClosedInfo,
) -> [f64; 2] {
    let Surface::Nurbs(ns) = surface else {
        return uv;
    };
    let Ok(base_d) = ns.eval(uv[0], uv[1]).map(|q| norm3(sub3(q, target_p3))) else {
        return uv;
    };
    if info.closed_u {
        let u_span = info.u_dom.1 - info.u_dom.0;
        let u_mid = 0.5 * (info.u_dom.0 + info.u_dom.1);
        if (uv[0] - prev[0]).abs() > 0.5 * u_span {
            let alt_u = if prev[0] > u_mid {
                info.u_dom.1
            } else {
                info.u_dom.0
            };
            if let Ok(q) = ns.eval(alt_u, uv[1])
                && norm3(sub3(q, target_p3)) <= base_d + 1e-7
            {
                uv[0] = alt_u;
            }
        }
    }
    if info.closed_v {
        let v_span = info.v_dom.1 - info.v_dom.0;
        let v_mid = 0.5 * (info.v_dom.0 + info.v_dom.1);
        if (uv[1] - prev[1]).abs() > 0.5 * v_span {
            let alt_v = if prev[1] > v_mid {
                info.v_dom.1
            } else {
                info.v_dom.0
            };
            if let Ok(q) = ns.eval(uv[0], alt_v)
                && norm3(sub3(q, target_p3)) <= base_d + 1e-7
            {
                uv[1] = alt_v;
            }
        }
    }
    uv
}

fn fix_seam_uv_collapse(
    surface: &Surface,
    face_sense: bool,
    closed_nurbs: Option<NurbsClosedInfo>,
    built: &mut [BuiltPcurve],
) -> Result<(), StepError> {
    let (per_u, per_v) = surface_periodicity(surface);
    let has_u_period = per_u || closed_nurbs.is_some_and(|i| i.closed_u);
    let has_v_period = per_v || closed_nurbs.is_some_and(|i| i.closed_v);
    if !has_u_period && !has_v_period {
        return Ok(());
    }

    let mut edge_uses: BTreeMap<EdgeId, Vec<usize>> = BTreeMap::new();
    for (idx, &(_, eid, _, _, _)) in built.iter().enumerate() {
        edge_uses.entry(eid).or_default().push(idx);
    }
    let seam_indices: Vec<(usize, usize)> = edge_uses
        .into_values()
        .filter_map(|idxs| {
            if idxs.len() == 2 {
                Some((idxs[0], idxs[1]))
            } else {
                None
            }
        })
        .collect();
    if seam_indices.is_empty() {
        return Ok(());
    }

    let (u_span, v_span) = if let Some(info) = closed_nurbs {
        (info.u_dom.1 - info.u_dom.0, info.v_dom.1 - info.v_dom.0)
    } else {
        (TAU, TAU)
    };

    let area_now = estimate_uv_loop_area(built)?;
    if area_now.abs() > 1e-6 {
        return Ok(());
    }

    // Shift one side of the seam edge across the periodic span to restore non-zero UV domain.
    let (i0, i1) = seam_indices[0];
    let want_pos = face_sense;
    let shifts = [
        (has_u_period, u_span, 0.0),
        (has_u_period, -u_span, 0.0),
        (has_v_period, 0.0, v_span),
        (has_v_period, 0.0, -v_span),
    ];
    for &(enabled, du, dv) in &shifts {
        if !enabled {
            continue;
        }
        for target_idx in [
            if built[i0].2 { i0 } else { i1 },
            if built[i0].2 { i1 } else { i0 },
        ] {
            let candidate = shift_pcurve_2d(&built[target_idx].4, du, dv);
            if pcurve_eval_valid(surface, &candidate, built[target_idx].3) {
                let saved = built[target_idx].4.clone();
                built[target_idx].4 = candidate;
                let area_new = estimate_uv_loop_area(built)?;
                if area_new.abs() > 1e-6
                    && ((area_new > 0.0) == want_pos || seam_indices.len() == 1)
                {
                    return Ok(());
                }
                built[target_idx].4 = saved;
            }
        }
    }
    Ok(())
}

fn sync_surviving_tolerances(
    model: &mut BrepModel,
    faces: &[FaceId],
    max_tol: f64,
) -> Result<(), StepError> {
    let tol_cap = max_tol.max(DEFAULT_EXACT_TOL);
    let mut edge_reqs: BTreeMap<EdgeId, f64> = BTreeMap::new();
    let mut vert_reqs: BTreeMap<cadr::brep::VertexId, f64> = BTreeMap::new();

    for &fid in faces {
        let Some(face) = model.faces.get(fid) else {
            continue;
        };
        let f_tol = model.face_tolerance(fid);
        let surface = &face.surface;
        let mut ces = model.loop_coedges(face.outer_loop)?;
        for &in_lid in &face.inner_loops {
            ces.extend(model.loop_coedges(in_lid)?);
        }

        for ce_id in ces {
            let Some(ce) = model.coedges.get(ce_id) else {
                continue;
            };
            let Some(edge) = model.edges.get(ce.edge) else {
                continue;
            };
            let mut req_e = model.edge_tolerance(ce.edge).max(f_tol);
            let (t0, t1) = edge.t_range;
            for k in 0..EDGE_CHECK_SAMPLES {
                let frac = (k as f64) / ((EDGE_CHECK_SAMPLES - 1) as f64);
                let t_raw = if k + 1 == EDGE_CHECK_SAMPLES {
                    t1
                } else {
                    t0 + frac * (t1 - t0)
                };
                let t_c = clamp_curve_t(&edge.curve, t_raw);
                let p_edge = edge.curve.try_eval(t_c)?;
                if let Ok((u, v)) = surface.uv_project(p_edge)
                    && let Ok(p_surf) = surface.try_eval(u, v)
                {
                    let es_gap = norm3(sub3(p_edge, p_surf));
                    if es_gap.is_finite() && es_gap > req_e && es_gap <= tol_cap {
                        req_e = req_e.max(es_gap * (1.0 + 1e-12));
                    }
                }
                if let Some(pc) = &ce.pcurve
                    && let Ok(uv) = pc.eval(clamp_curve2d_t(pc, t_raw))
                    && let Ok(p_pc) = surface.try_eval(uv[0], uv[1])
                {
                    let pc_dev = norm3(sub3(p_edge, p_pc));
                    if pc_dev.is_finite() && pc_dev > req_e && pc_dev <= tol_cap {
                        req_e = req_e.max(pc_dev * (1.0 + 1e-12));
                    }
                }
            }
            edge_reqs
                .entry(ce.edge)
                .and_modify(|cur| *cur = cur.max(req_e))
                .or_insert(req_e);

            let p_c0 = edge.curve.try_eval(clamp_curve_t(&edge.curve, t0))?;
            let p_c1 = edge.curve.try_eval(clamp_curve_t(&edge.curve, t1))?;
            for (vid, p_c) in [(edge.start, p_c0), (edge.end, p_c1)] {
                let Some(vtx) = model.vertices.get(vid) else {
                    continue;
                };
                let mut req_v = model.vertex_tolerance(vid).max(req_e);
                let ve_gap = norm3(sub3(p_c, vtx.point));
                if ve_gap.is_finite() && ve_gap > req_v && ve_gap <= tol_cap {
                    req_v = req_v.max(ve_gap * (1.0 + 1e-12));
                }
                if let Ok((u, v)) = surface.uv_project(vtx.point)
                    && let Ok(q_s) = surface.try_eval(u, v)
                {
                    let vs_gap = norm3(sub3(vtx.point, q_s));
                    if vs_gap.is_finite() && vs_gap > req_v && vs_gap <= tol_cap {
                        req_v = req_v.max(vs_gap * (1.0 + 1e-12));
                    }
                }
                vert_reqs
                    .entry(vid)
                    .and_modify(|cur| *cur = cur.max(req_v))
                    .or_insert(req_v);
            }
        }
    }

    for (eid, req_e) in edge_reqs {
        if req_e > model.edge_tolerance(eid) {
            model.set_edge_tolerance(eid, req_e)?;
        }
        if let Some(e) = model.edges.get(eid) {
            for vid in [e.start, e.end] {
                vert_reqs
                    .entry(vid)
                    .and_modify(|cur| *cur = cur.max(req_e))
                    .or_insert(req_e);
            }
        }
    }
    for (vid, req_v) in vert_reqs {
        if req_v > model.vertex_tolerance(vid) {
            model.set_vertex_tolerance(vid, req_v)?;
        }
    }
    Ok(())
}

fn pcurve_eval_valid(surface: &Surface, pc: &Curve2d, t_range: (f64, f64)) -> bool {
    let t_mid = 0.5 * (t_range.0 + t_range.1);
    pc.eval(t_mid)
        .ok()
        .and_then(|uv| surface.try_eval(uv[0], uv[1]).ok())
        .is_some()
}

fn estimate_uv_loop_area(built: &[BuiltPcurve]) -> Result<f64, StepError> {
    let mut pts = Vec::new();
    for &(_, _, sense, (t0, t1), ref pc) in built {
        let n_sub = if matches!(pc, Curve2d::Line { .. }) {
            1usize
        } else {
            16usize
        };
        for k in 0..=n_sub {
            let frac = (k as f64) / (n_sub as f64);
            let t = if k == n_sub {
                if sense { t1 } else { t0 }
            } else if sense {
                t0 + frac * (t1 - t0)
            } else {
                t1 - frac * (t1 - t0)
            };
            pts.push(pc.eval(clamp_curve2d_t(pc, t))?);
        }
    }
    if pts.len() < 3 {
        return Ok(0.0);
    }
    let mut area = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
    }
    Ok(area)
}

fn shift_pcurve_2d(pc: &Curve2d, du: f64, dv: f64) -> Curve2d {
    match pc {
        Curve2d::Line { origin, dir } => Curve2d::Line {
            origin: [origin[0] + du, origin[1] + dv],
            dir: *dir,
        },
        Curve2d::Circle { center, radius } => Curve2d::Circle {
            center: [center[0] + du, center[1] + dv],
            radius: *radius,
        },
        Curve2d::Nurbs(nc) => {
            let shifted: Vec<[f64; 3]> = nc
                .control_points()
                .iter()
                .map(|&[wu, wv, w]| [wu + w * du, wv + w * dv, w])
                .collect();
            NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), shifted)
                .map(Curve2d::Nurbs)
                .unwrap_or_else(|_| pc.clone())
        }
    }
}

fn max_proj_pcurve_err(
    surface: &Surface,
    curve: &Curve,
    pc: &Curve2d,
    ts: &[f64],
    surf_pts: &[[f64; 3]],
) -> Result<f64, StepError> {
    let mut max_err = 0.0_f64;
    for (&t, &p_ref) in ts.iter().zip(surf_pts.iter()) {
        let uv = pc.eval(clamp_curve2d_t(pc, t))?;
        let p_surf = surface.try_eval(uv[0], uv[1])?;
        max_err = max_err.max(norm3(sub3(p_surf, p_ref)));
    }
    for w in ts.windows(2) {
        let tm = 0.5 * (w[0] + w[1]);
        let uv = pc.eval(clamp_curve2d_t(pc, tm))?;
        let p_surf = surface.try_eval(uv[0], uv[1])?;
        let p_curve_mid = curve.try_eval(clamp_curve_t(curve, tm))?;
        let (pu, pv) = surface.uv_project(p_curve_mid)?;
        let p_ref_mid = surface.try_eval(pu, pv)?;
        max_err = max_err.max(norm3(sub3(p_surf, p_ref_mid)));
    }
    Ok(max_err)
}

fn project_singular_aware(
    surface: &Surface,
    curve: &Curve,
    t: f64,
    t_range: (f64, f64),
    p3: [f64; 3],
) -> Result<[f64; 2], StepError> {
    let (u, v) = surface.uv_project(p3)?;
    let clamped_v = match surface {
        Surface::Sphere { .. } if v.abs() >= FRAC_PI_2 - 1e-7 => {
            Some(v.clamp(-FRAC_PI_2, FRAC_PI_2))
        }
        Surface::Cone { .. } if v.abs() <= 1e-7 => Some(0.0),
        _ => None,
    };
    if let Some(target_v) = clamped_v {
        let eps = 1e-5 * (t_range.1 - t_range.0);
        let t_in = if (t - t_range.0).abs() < eps {
            (t + eps).min(t_range.1)
        } else {
            (t - eps).max(t_range.0)
        };
        let (u_in, _) = surface.uv_project(curve.try_eval(clamp_curve_t(curve, t_in))?)?;
        Ok([u_in, target_v])
    } else {
        Ok([u, v])
    }
}

fn interpolate_pcurve_2d(
    uvs: &[[f64; 2]],
    params: &[f64],
    degree: usize,
) -> Result<NurbsCurve2d, StepError> {
    let n = uvs.len();
    if n != params.len() || n <= degree || degree == 0 {
        return Err(StepError::Healing(
            "invalid sample count for 2D pcurve interpolation".to_string(),
        ));
    }
    let m = n + degree + 1;
    let mut knots = vec![0.0; m];
    let u_min = params[0];
    let u_max = params[n - 1];
    knots[..=degree].fill(u_min);
    knots[n..].fill(u_max);
    for j in 1..(n - degree) {
        let sum: f64 = params[j..(j + degree)].iter().sum();
        knots[j + degree] = sum / (degree as f64);
    }

    let mut mat = vec![vec![0.0; n]; n];
    for (row_idx, &u) in params.iter().enumerate() {
        let span = find_span(n, degree, u, &knots)?;
        let basis = basis_funs(span, u, degree, &knots)?;
        let base = span - degree;
        for (j, &val) in basis.iter().enumerate() {
            mat[row_idx][base + j] = val;
        }
    }
    let mut rhs = uvs.to_vec();
    solve_dense_2d(&mut mat, &mut rhs)?;
    let weights = vec![1.0; n];
    Ok(NurbsCurve2d::from_cartesian_weights(
        degree, knots, &rhs, &weights,
    )?)
}

fn solve_dense_2d(mat: &mut [Vec<f64>], rhs: &mut [[f64; 2]]) -> Result<(), StepError> {
    let n = mat.len();
    for col in 0..n {
        let mut piv = col;
        let mut max_v = mat[col][col].abs();
        for (row, r_vals) in mat.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-14 {
            return Err(StepError::Healing(
                "singular collocation matrix in 2D pcurve interpolation".to_string(),
            ));
        }
        if piv != col {
            mat.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = mat[col][col];
        for row in (col + 1)..n {
            let factor = mat[row][col] / diag;
            if factor == 0.0 {
                continue;
            }
            mat[row][col] = 0.0;
            for k in (col + 1)..n {
                mat[row][k] -= factor * mat[col][k];
            }
            rhs[row][0] -= factor * rhs[col][0];
            rhs[row][1] -= factor * rhs[col][1];
        }
    }
    for i in (0..n).rev() {
        for d in 0..2 {
            let mut sum = rhs[i][d];
            for j in (i + 1)..n {
                sum -= mat[i][j] * rhs[j][d];
            }
            rhs[i][d] = sum / mat[i][i];
        }
    }
    Ok(())
}

#[inline]
fn surface_periodicity(surface: &Surface) -> (bool, bool) {
    match surface {
        Surface::Cylinder { .. } | Surface::Cone { .. } | Surface::Sphere { .. } => (true, false),
        Surface::Torus { .. } => (true, true),
        Surface::Plane { .. } | Surface::Nurbs(_) => (false, false),
    }
}

#[inline]
fn is_singular_uv(surface: &Surface, uv: [f64; 2]) -> bool {
    match surface {
        Surface::Sphere { .. } => uv[1].abs() >= FRAC_PI_2 - 1e-7,
        Surface::Cone { .. } => uv[1].abs() <= 1e-7,
        _ => false,
    }
}

#[inline]
fn wrap_near(val: f64, target: f64) -> f64 {
    let k = ((target - val) / TAU).round();
    val + k * TAU
}

#[inline]
fn clamp_to_domain(t: f64, d0: f64, d1: f64) -> f64 {
    if t >= d0 - 1e-12 && t <= d1 + 1e-12 {
        t.clamp(d0, d1)
    } else {
        t
    }
}

#[inline]
fn clamp_curve_t(curve: &Curve, t: f64) -> f64 {
    match curve {
        Curve::Nurbs(nc) => {
            let (d0, d1) = nc.domain();
            clamp_to_domain(t, d0, d1)
        }
        _ => t,
    }
}

#[inline]
fn clamp_curve2d_t(curve: &Curve2d, t: f64) -> f64 {
    match curve {
        Curve2d::Nurbs(nc) => {
            let (d0, d1) = nc.domain();
            clamp_to_domain(t, d0, d1)
        }
        _ => t,
    }
}
