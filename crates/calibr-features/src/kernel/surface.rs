//! Open-shell NURBS loft, sweep, boundary, trim, extend, and knit operations.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use cadr::brep::{
    BoundaryContinuity, BoundaryContinuityConstraint, BoundaryFillSpec, BrepError, BrepModel,
    Curve, Curve2d, Edge, EdgeId, EndCondition, EvolutionHistory, FaceId, OriginFeature, SewConfig,
    ShellId, Surface, SurfaceExtendSide, VertexId, extend_surface, fill_surface_g2, knit_faces,
    sew_faces, sweep_nurbs_surface, sweep_nurbs_two_rail_surface, trim_mutual_surfaces,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};

use crate::error::FeatureError;
use crate::spec::{
    BoundaryContinuitySpec, BoundarySurfaceSpec, LoftSurfaceSpec, NurbsLoftEndCondition,
    SurfaceExtendSideSpec, SurfaceExtendSpec, SurfaceKnitSpec, SurfaceTrimSpec, SweepSurfaceSpec,
};

use super::helpers::{
    HistoryRoleKind, add3, build_spine_nurbs_curve, enrich_step_history, norm3, scale3, sub3,
    to_cadr_end_condition,
};
use super::sheet_metal::intern_patch_edge;
use super::solid::KernelSolid;

/// Converts a [`SurfaceExtendSideSpec`] into the kernel [`SurfaceExtendSide`].
const fn to_cadr_extend_side(side: SurfaceExtendSideSpec) -> SurfaceExtendSide {
    match side {
        SurfaceExtendSideSpec::UMin => SurfaceExtendSide::UMin,
        SurfaceExtendSideSpec::UMax => SurfaceExtendSide::UMax,
        SurfaceExtendSideSpec::VMin => SurfaceExtendSide::VMin,
        SurfaceExtendSideSpec::VMax => SurfaceExtendSide::VMax,
    }
}

pub(super) fn build_open_nurbs_face_solid(
    surf: NurbsSurface,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    build_open_nurbs_face_solid_with_sense(surf, true, origin)
}

pub(super) fn build_open_nurbs_face_solid_with_sense(
    surf: NurbsSurface,
    sense: bool,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();
    let (u0, u1) = surf.domain_u();
    let (v0, v1) = surf.domain_v();
    let du = u1 - u0;
    let dv = v1 - v0;

    let v00 = model.add_vertex(surf.eval(u0, v0).map_err(BrepError::from)?)?;
    let v10 = model.add_vertex(surf.eval(u1, v0).map_err(BrepError::from)?)?;
    let v11 = model.add_vertex(surf.eval(u1, v1).map_err(BrepError::from)?)?;
    let v01 = model.add_vertex(surf.eval(u0, v1).map_err(BrepError::from)?)?;

    let e0 = model.add_edge(
        v00,
        v10,
        Curve::Nurbs(surf.isocurve_v(v0).map_err(BrepError::from)?),
        (u0, u1),
    );
    let e1 = model.add_edge(
        v10,
        v11,
        Curve::Nurbs(surf.isocurve_u(u1).map_err(BrepError::from)?),
        (v0, v1),
    );
    let e2 = model.add_edge(
        v01,
        v11,
        Curve::Nurbs(surf.isocurve_v(v1).map_err(BrepError::from)?),
        (u0, u1),
    );
    let e3 = model.add_edge(
        v00,
        v01,
        Curve::Nurbs(surf.isocurve_u(u0).map_err(BrepError::from)?),
        (v0, v1),
    );

    let _ = model.add_face_with_loops(
        shell_id,
        Surface::Nurbs(surf),
        sense,
        &[
            (
                e0,
                true,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [du, 0.0],
                }),
            ),
            (
                e1,
                true,
                Some(Curve2d::Line {
                    origin: [u1, v0],
                    dir: [0.0, dv],
                }),
            ),
            (
                e2,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v1],
                    dir: [du, 0.0],
                }),
            ),
            (
                e3,
                false,
                Some(Curve2d::Line {
                    origin: [u0, v0],
                    dir: [0.0, dv],
                }),
            ),
        ],
        &[],
    )?;

    let ks = KernelSolid::new(model, solid_id)?;
    ks.validate_open_shell()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
    Ok((ks, hist))
}

pub(super) fn partition_connected_face_components(
    src: &BrepModel,
    face_ids: &[FaceId],
) -> Vec<Vec<FaceId>> {
    let face_set: BTreeSet<FaceId> = face_ids.iter().copied().collect();
    let mut edge_to_faces: BTreeMap<EdgeId, Vec<FaceId>> = BTreeMap::new();
    for &fid in face_ids {
        let Some(face) = src.faces.get(fid) else {
            continue;
        };
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            let Ok(ces) = src.loop_coedges(lid) else {
                continue;
            };
            for ce_id in ces {
                if let Some(ce) = src.coedges.get(ce_id) {
                    edge_to_faces.entry(ce.edge).or_default().push(fid);
                }
            }
        }
    }
    let mut adj: BTreeMap<FaceId, BTreeSet<FaceId>> = BTreeMap::new();
    for faces in edge_to_faces.values() {
        for &fa in faces {
            for &fb in faces {
                if fa != fb {
                    adj.entry(fa).or_default().insert(fb);
                }
            }
        }
    }
    let mut visited: BTreeSet<FaceId> = BTreeSet::new();
    let mut components = Vec::new();
    for &seed in face_ids {
        if !face_set.contains(&seed) || !visited.insert(seed) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(seed);
        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            if let Some(nbs) = adj.get(&cur) {
                for &nb in nbs {
                    if visited.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }
        }
        components.push(comp);
    }
    components
}

pub(super) fn pack_faces_into_open_shell_solid(
    src: &BrepModel,
    face_ids: &[FaceId],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if face_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface operation produced zero faces".to_string(),
        ));
    }
    let components = partition_connected_face_components(src, face_ids);
    if components.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface operation produced zero valid faces".to_string(),
        ));
    }
    let mut dst = BrepModel::new();
    let (solid_id, outer_shell) = dst.create_solid_shell();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();

    for (comp_idx, comp_faces) in components.into_iter().enumerate() {
        let shell_id = if comp_idx == 0 {
            outer_shell
        } else {
            dst.add_void_shell(solid_id)?
        };
        for old_fid in comp_faces {
            let old_face = src
                .faces
                .get(old_fid)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
            let outer_ces = src.loop_coedges(old_face.outer_loop)?;
            let mut mapped_outer = Vec::with_capacity(outer_ces.len());
            for ce_id in outer_ces {
                let ce = src.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(src, &mut dst, &mut v_map, &mut e_map, ce.edge)?;
                mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
            for &in_lid in &old_face.inner_loops {
                let ces = src.loop_coedges(in_lid)?;
                let mut inner_vec = Vec::with_capacity(ces.len());
                for ce_id in ces {
                    let ce = src.coedges.get(ce_id).ok_or_else(|| {
                        BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                    })?;
                    let new_eid =
                        intern_patch_edge(src, &mut dst, &mut v_map, &mut e_map, ce.edge)?;
                    inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
                }
                mapped_inners.push(inner_vec);
            }
            let new_fid = dst.add_face_with_loops(
                shell_id,
                old_face.surface.clone(),
                old_face.sense,
                &mapped_outer,
                &mapped_inners,
            )?;
            if let Some(nf) = dst.faces.get_mut(new_fid) {
                nf.exact_plane = old_face.exact_plane.clone();
            }
        }
    }

    let ks = KernelSolid::new(dst, solid_id)?;
    ks.validate_open_shell()?;
    let mut hist = EvolutionHistory::new();
    enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
    Ok((ks, hist))
}

fn copy_body_faces_into_model(
    src: &KernelSolid,
    dst: &mut BrepModel,
    dst_shell: ShellId,
) -> Result<Vec<FaceId>, FeatureError> {
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut out = Vec::new();

    for old_fid in src.face_ids() {
        let old_face = src
            .model
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let outer_ces = src.model.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce =
                src.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            let new_eid = intern_patch_edge(&src.model, dst, &mut v_map, &mut e_map, ce.edge)?;
            mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
        }
        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            let ces = src.model.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = src.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(&src.model, dst, &mut v_map, &mut e_map, ce.edge)?;
                inner_vec.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            mapped_inners.push(inner_vec);
        }
        let new_fid = dst.add_face_with_loops(
            dst_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &mapped_inners,
        )?;
        if let Some(nf) = dst.faces.get_mut(new_fid) {
            nf.exact_plane = old_face.exact_plane.clone();
        }
        out.push(new_fid);
    }

    Ok(out)
}

fn dehomogenize_ctrl(c: [f64; 4]) -> [f64; 3] {
    let w = if c[3].abs() > 1e-14 { c[3] } else { 1.0 };
    [c[0] / w, c[1] / w, c[2] / w]
}

fn averaged_section_v_params(compat: &[NurbsCurve]) -> Vec<f64> {
    let num_sec = compat.len();
    if num_sec <= 1 {
        return vec![0.0; num_sec];
    }
    let uniform = || -> Vec<f64> {
        (0..num_sec)
            .map(|j| (j as f64) / ((num_sec - 1) as f64))
            .collect()
    };
    let num_u = compat[0].num_control_points();
    let mut v_sum = vec![0.0_f64; num_sec];
    let mut valid_cols = 0usize;
    for i in 0..num_u {
        let mut chord = vec![0.0_f64; num_sec];
        for j in 1..num_sec {
            let p_prev = dehomogenize_ctrl(compat[j - 1].control_points()[i]);
            let p_cur = dehomogenize_ctrl(compat[j].control_points()[i]);
            let d = norm3(sub3(p_cur, p_prev)).sqrt();
            chord[j] = chord[j - 1] + d;
        }
        let total = chord[num_sec - 1];
        if total.is_finite() && total > 1e-14 {
            let ok = chord[1..(num_sec - 1)].iter().all(|&c| {
                let u = c / total;
                u.is_finite() && u > 0.0 && u < 1.0
            });
            if ok {
                for (sum, &c) in v_sum[1..(num_sec - 1)]
                    .iter_mut()
                    .zip(&chord[1..(num_sec - 1)])
                {
                    *sum += c / total;
                }
                v_sum[num_sec - 1] += 1.0;
                valid_cols += 1;
            }
        }
    }
    if valid_cols == 0 {
        return uniform();
    }
    let mut v_bar = vec![0.0_f64; num_sec];
    v_bar[num_sec - 1] = 1.0;
    for (slot, &sum) in v_bar[1..(num_sec - 1)]
        .iter_mut()
        .zip(&v_sum[1..(num_sec - 1)])
    {
        *slot = sum / (valid_cols as f64);
    }
    for pair in v_bar.windows(2) {
        if pair[1] <= pair[0] + 1e-12 {
            return uniform();
        }
    }
    v_bar
}

fn build_g0_piecewise_linear_surface(
    compat: &[NurbsCurve],
    v_bar: &[f64],
) -> Result<NurbsSurface, FeatureError> {
    let deg_u = compat[0].degree();
    let knots_u = compat[0].knots().to_vec();
    let num_u = compat[0].num_control_points();
    let num_v = compat.len();
    let mut knots_v = Vec::with_capacity(num_v + 2);
    knots_v.push(0.0);
    knots_v.push(0.0);
    if num_v > 2 {
        knots_v.extend_from_slice(&v_bar[1..(num_v - 1)]);
    }
    knots_v.push(1.0);
    knots_v.push(1.0);
    let mut ctrl_pts = Vec::with_capacity(num_u * num_v);
    for i in 0..num_u {
        for sec in compat {
            ctrl_pts.push(sec.control_points()[i]);
        }
    }
    Ok(
        NurbsSurface::new(deg_u, 1, knots_u, knots_v, num_u, num_v, ctrl_pts)
            .map_err(BrepError::from)?,
    )
}

type BoundaryDerivs4 = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[f64; 3]>);

fn estimate_section_boundary_derivs(compat: &[NurbsCurve], v_bar: &[f64]) -> BoundaryDerivs4 {
    let num_u = compat[0].num_control_points();
    let num_sec = compat.len();
    let mut s_d1 = Vec::with_capacity(num_u);
    let mut e_d1 = Vec::with_capacity(num_u);
    let mut s_d2 = Vec::with_capacity(num_u);
    let mut e_d2 = Vec::with_capacity(num_u);

    for i in 0..num_u {
        let p = |j: usize| dehomogenize_ctrl(compat[j].control_points()[i]);
        if num_sec <= 2 {
            let dv = (v_bar[1] - v_bar[0]).max(1e-9);
            let d1 = scale3(sub3(p(1), p(0)), 1.0 / dv);
            s_d1.push(d1);
            e_d1.push(d1);
            s_d2.push([0.0; 3]);
            e_d2.push([0.0; 3]);
        } else {
            let h0 = (v_bar[1] - v_bar[0]).max(1e-9);
            let h1 = (v_bar[2] - v_bar[1]).max(1e-9);
            let sec0 = scale3(sub3(p(1), p(0)), 1.0 / h0);
            let sec1 = scale3(sub3(p(2), p(1)), 1.0 / h1);
            let c_start = scale3(sub3(sec1, sec0), 1.0 / (h0 + h1));
            s_d2.push(scale3(c_start, 2.0));
            s_d1.push(sub3(sec0, scale3(c_start, h0)));

            let k = num_sec - 1;
            let ha = (v_bar[k - 1] - v_bar[k - 2]).max(1e-9);
            let hb = (v_bar[k] - v_bar[k - 1]).max(1e-9);
            let seca = scale3(sub3(p(k - 1), p(k - 2)), 1.0 / ha);
            let secb = scale3(sub3(p(k), p(k - 1)), 1.0 / hb);
            let c_end = scale3(sub3(secb, seca), 1.0 / (ha + hb));
            e_d2.push(scale3(c_end, 2.0));
            e_d1.push(add3(secb, scale3(c_end, hb)));
        }
    }
    (s_d1, e_d1, s_d2, e_d2)
}

fn estimate_section_secant_d1(
    compat: &[NurbsCurve],
    v_bar: &[f64],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let num_u = compat[0].num_control_points();
    let num_sec = compat.len();
    let mut s_d1 = Vec::with_capacity(num_u);
    let mut e_d1 = Vec::with_capacity(num_u);
    let dv0 = (v_bar[1] - v_bar[0]).max(1e-9);
    let k = num_sec - 1;
    let dv1 = (v_bar[k] - v_bar[k - 1]).max(1e-9);
    for i in 0..num_u {
        let p = |j: usize| dehomogenize_ctrl(compat[j].control_points()[i]);
        s_d1.push(scale3(sub3(p(1), p(0)), 1.0 / dv0));
        e_d1.push(scale3(sub3(p(k), p(k - 1)), 1.0 / dv1));
    }
    (s_d1, e_d1)
}

fn sample_surface_sections_v(
    surf: &NurbsSurface,
    n_sections: usize,
) -> Result<Vec<NurbsCurve>, FeatureError> {
    let count = n_sections.max(2);
    let (v0, v1) = surf.domain_v();
    let mut sections = Vec::with_capacity(count);
    for k in 0..count {
        let v = v0 + (v1 - v0) * ((k as f64) / ((count - 1) as f64));
        sections.push(surf.isocurve_v(v).map_err(BrepError::from)?);
    }
    Ok(sections)
}

fn apply_loft_continuity(
    compat: &[NurbsCurve],
    start_condition: NurbsLoftEndCondition,
    end_condition: NurbsLoftEndCondition,
    continuity: BoundaryContinuitySpec,
) -> Result<NurbsSurface, FeatureError> {
    let v_bar = averaged_section_v_params(compat);
    let n_u = compat[0].num_control_points();
    match continuity {
        BoundaryContinuitySpec::G0 => build_g0_piecewise_linear_surface(compat, &v_bar),
        _ if compat.len() == 2
            && start_condition == NurbsLoftEndCondition::Free
            && end_condition == NurbsLoftEndCondition::Free =>
        {
            Ok(NurbsSurface::interpolate_g2(compat, None, None, None, None)
                .map_err(BrepError::from)?)
        }
        BoundaryContinuitySpec::G1 => {
            let (est_sd1, est_ed1) = estimate_section_secant_d1(compat, &v_bar);
            let s_d1 = match to_cadr_end_condition(start_condition) {
                EndCondition::Free => est_sd1,
                EndCondition::Tangent(d1) | EndCondition::Curvature { d1, .. } => vec![d1; n_u],
            };
            let e_d1 = match to_cadr_end_condition(end_condition) {
                EndCondition::Free => est_ed1,
                EndCondition::Tangent(d1) | EndCondition::Curvature { d1, .. } => vec![d1; n_u],
            };
            Ok(
                NurbsSurface::interpolate_g2(compat, Some(&s_d1), Some(&e_d1), None, None)
                    .map_err(BrepError::from)?,
            )
        }
        BoundaryContinuitySpec::G2 => {
            let (est_sd1, est_ed1, est_sd2, est_ed2) =
                estimate_section_boundary_derivs(compat, &v_bar);
            let (s_d1, s_d2) = match to_cadr_end_condition(start_condition) {
                EndCondition::Free => (est_sd1, est_sd2),
                EndCondition::Tangent(d1) => (vec![d1; n_u], est_sd2),
                EndCondition::Curvature { d1, d2 } => (vec![d1; n_u], vec![d2; n_u]),
            };
            let (e_d1, e_d2) = match to_cadr_end_condition(end_condition) {
                EndCondition::Free => (est_ed1, est_ed2),
                EndCondition::Tangent(d1) => (vec![d1; n_u], est_ed2),
                EndCondition::Curvature { d1, d2 } => (vec![d1; n_u], vec![d2; n_u]),
            };
            Ok(NurbsSurface::interpolate_g2(
                compat,
                Some(&s_d1),
                Some(&e_d1),
                Some(&s_d2),
                Some(&e_d2),
            )
            .map_err(BrepError::from)?)
        }
    }
}

/// Lofts an open NURBS surface shell through ordered 3D section curves and optional guide rails.
pub fn kernel_loft_surface(
    spec: &LoftSurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.sections.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "loft_surface requires at least 2 sections, got {}",
            spec.sections.len()
        )));
    }
    let mut sections = Vec::with_capacity(spec.sections.len());
    for sec in &spec.sections {
        sections.push(build_spine_nurbs_curve(sec, false)?);
    }
    let surf = if spec.guides.is_empty() {
        let compat = NurbsCurve::make_compatible(&sections).map_err(BrepError::from)?;
        apply_loft_continuity(
            &compat,
            spec.start_condition,
            spec.end_condition,
            spec.continuity,
        )?
    } else {
        let mut guides = Vec::with_capacity(spec.guides.len());
        for guide_pts in &spec.guides {
            guides.push(build_spine_nurbs_curve(guide_pts, false)?);
        }
        let gordon = NurbsSurface::gordon_surface(&sections, &guides).map_err(BrepError::from)?;
        match spec.continuity {
            BoundaryContinuitySpec::G0 => {
                let sampled = sample_surface_sections_v(&gordon, gordon.num_v().clamp(2, 9))?;
                let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                apply_loft_continuity(
                    &compat,
                    NurbsLoftEndCondition::Free,
                    NurbsLoftEndCondition::Free,
                    BoundaryContinuitySpec::G0,
                )?
            }
            BoundaryContinuitySpec::G1 => gordon,
            BoundaryContinuitySpec::G2 => {
                if gordon.degree_v() >= 5 {
                    gordon
                } else {
                    let sampled = sample_surface_sections_v(&gordon, gordon.num_v().clamp(4, 17))?;
                    let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                    apply_loft_continuity(
                        &compat,
                        NurbsLoftEndCondition::Free,
                        NurbsLoftEndCondition::Free,
                        BoundaryContinuitySpec::G2,
                    )?
                }
            }
        }
    };
    build_open_nurbs_face_solid(surf, origin)
}

/// Sweeps an open 1-rail or 2-rail NURBS surface shell from `spec`.
pub fn kernel_sweep_surface(
    spec: &SweepSurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let profile = build_spine_nurbs_curve(&spec.profile_points, false)?;
    let rail1 = build_spine_nurbs_curve(&spec.rail_points, false)?;
    let base_surf = if let Some(ref rail2_pts) = spec.rail2_points {
        let rail2 = build_spine_nurbs_curve(rail2_pts, false)?;
        sweep_nurbs_two_rail_surface(&profile, &rail1, &rail2, spec.tolerance_mm)?
    } else {
        sweep_nurbs_surface(&[(0.0, profile)], &rail1, spec.spine_samples)?
    };
    let surf = match spec.continuity {
        BoundaryContinuitySpec::G0 => {
            let sampled = sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(2, 9))?;
            let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
            apply_loft_continuity(
                &compat,
                NurbsLoftEndCondition::Free,
                NurbsLoftEndCondition::Free,
                BoundaryContinuitySpec::G0,
            )?
        }
        BoundaryContinuitySpec::G1 => {
            if base_surf.degree_v() >= 3 {
                base_surf
            } else {
                let sampled =
                    sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(4, 17))?;
                let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
                apply_loft_continuity(
                    &compat,
                    NurbsLoftEndCondition::Free,
                    NurbsLoftEndCondition::Free,
                    BoundaryContinuitySpec::G1,
                )?
            }
        }
        BoundaryContinuitySpec::G2 => {
            let sampled = sample_surface_sections_v(&base_surf, base_surf.num_v().clamp(4, 17))?;
            let compat = NurbsCurve::make_compatible(&sampled).map_err(BrepError::from)?;
            apply_loft_continuity(
                &compat,
                NurbsLoftEndCondition::Free,
                NurbsLoftEndCondition::Free,
                BoundaryContinuitySpec::G2,
            )?
        }
    };
    build_open_nurbs_face_solid(surf, origin)
}

fn to_cadr_boundary_continuity(c: BoundaryContinuitySpec) -> BoundaryContinuity {
    match c {
        BoundaryContinuitySpec::G0 => BoundaryContinuity::G0,
        BoundaryContinuitySpec::G1 => BoundaryContinuity::G1,
        BoundaryContinuitySpec::G2 => BoundaryContinuity::G2,
    }
}

fn point_dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn point_to_segment_dist3(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab_len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab_len2 <= 1e-24 {
        0.0
    } else {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len2).clamp(0.0, 1.0)
    };
    let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    point_dist3(p, q)
}

fn curve_point_to_edge_dist(
    edge: &Edge,
    p: [f64; 3],
    alpha: f64,
    forward: bool,
) -> Result<f64, FeatureError> {
    let (t0, t1) = edge.t_range;
    let t_direct = if forward {
        t0 + alpha * (t1 - t0)
    } else {
        t1 - alpha * (t1 - t0)
    };
    let direct_err = point_dist3(p, edge.curve.try_eval(t_direct)?);
    if direct_err <= 1e-6 {
        return Ok(direct_err);
    }

    const SAMPLES: usize = 16;
    let mut best = direct_err;
    let mut prev = edge.curve.try_eval(t0)?;
    for k in 1..=SAMPLES {
        let t = t0 + (t1 - t0) * (k as f64 / SAMPLES as f64);
        let cur = edge.curve.try_eval(t)?;
        let d = point_to_segment_dist3(p, prev, cur);
        if d < best {
            best = d;
        }
        prev = cur;
    }
    Ok(best)
}

pub(super) fn collect_boundary_continuity_constraints(
    target: &KernelSolid,
    curves: &[NurbsCurve],
    continuity: BoundaryContinuity,
    tolerance_mm: f64,
) -> Result<Vec<BoundaryContinuityConstraint>, FeatureError> {
    if continuity == BoundaryContinuity::G0 || curves.is_empty() {
        return Ok(Vec::new());
    }

    let mut edge_faces: BTreeMap<EdgeId, BTreeSet<FaceId>> = BTreeMap::new();
    for fid in target.face_ids() {
        let Some(face) = target.model.faces.get(fid) else {
            continue;
        };
        for lid in std::iter::once(face.outer_loop).chain(face.inner_loops.iter().copied()) {
            let Ok(ces) = target.model.loop_coedges(lid) else {
                continue;
            };
            for ce_id in ces {
                if let Some(ce) = target.model.coedges.get(ce_id) {
                    edge_faces.entry(ce.edge).or_default().insert(fid);
                }
            }
        }
    }

    if edge_faces.is_empty() {
        return Ok(Vec::new());
    }

    let tol = tolerance_mm.max(1e-6);
    let mut constraints = Vec::new();

    for (boundary_index, curve) in curves.iter().enumerate() {
        let (u0, u1) = curve.domain();
        let c0 = curve.eval(u0).map_err(BrepError::from)?;
        let c1 = curve.eval(u1).map_err(BrepError::from)?;
        let c_q1 = curve.eval(u0 + 0.25 * (u1 - u0)).map_err(BrepError::from)?;
        let c_mid = curve.eval(u0 + 0.50 * (u1 - u0)).map_err(BrepError::from)?;
        let c_q3 = curve.eval(u0 + 0.75 * (u1 - u0)).map_err(BrepError::from)?;

        // Tuple: (is_interior_edge, max_error, neighbor_face) so free edges win over interior edges.
        let mut best: Option<(bool, f64, FaceId)> = None;

        for (&eid, faces) in &edge_faces {
            let Some(&neighbor_face) = faces.iter().next() else {
                continue;
            };
            let Some(edge) = target.model.edges.get(eid) else {
                continue;
            };
            let (Some(v_start), Some(v_end)) = (
                target.model.vertices.get(edge.start),
                target.model.vertices.get(edge.end),
            ) else {
                continue;
            };

            let d00 = point_dist3(c0, v_start.point);
            let d11 = point_dist3(c1, v_end.point);
            let d01 = point_dist3(c0, v_end.point);
            let d10 = point_dist3(c1, v_start.point);

            let (forward, end_err) = if d00 <= tol && d11 <= tol {
                (true, d00.max(d11))
            } else if d01 <= tol && d10 <= tol {
                (false, d01.max(d10))
            } else {
                continue;
            };

            let mid_err = curve_point_to_edge_dist(edge, c_mid, 0.50, forward)?;
            if mid_err > tol {
                continue;
            }
            let q1_err = curve_point_to_edge_dist(edge, c_q1, 0.25, forward)?;
            if q1_err > tol {
                continue;
            }
            let q3_err = curve_point_to_edge_dist(edge, c_q3, 0.75, forward)?;
            if q3_err > tol {
                continue;
            }

            let max_err = end_err.max(mid_err).max(q1_err).max(q3_err);
            let is_interior = faces.len() > 1;
            let replace = match best {
                None => true,
                Some((best_interior, best_err, _)) => {
                    (!is_interior && best_interior)
                        || (is_interior == best_interior && max_err < best_err)
                }
            };
            if replace {
                best = Some((is_interior, max_err, neighbor_face));
            }
        }

        if let Some((_, _, neighbor_face)) = best {
            constraints.push(BoundaryContinuityConstraint {
                boundary_index,
                continuity,
                neighbor_face,
            });
        }
    }

    Ok(constraints)
}

/// Constructs an open G2 boundary-fill surface shell from `spec`.
///
/// When `target` is `Some`, existing faces sharing edges with `spec.boundary_curves`
/// automatically supply [`BoundaryContinuityConstraint`] entries into
/// [`BoundaryFillSpec::adjacent_tangents`].
pub fn kernel_boundary_surface(
    target: Option<&KernelSolid>,
    spec: &BoundarySurfaceSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.boundary_curves.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "boundary_surface requires at least 2 boundary curves, got {}",
            spec.boundary_curves.len()
        )));
    }
    let mut curves = Vec::with_capacity(spec.boundary_curves.len());
    for pts in &spec.boundary_curves {
        curves.push(build_spine_nurbs_curve(pts, false)?);
    }
    let continuity = to_cadr_boundary_continuity(spec.continuity);
    let (mut model, adjacent_tangents) = match target {
        Some(existing) => {
            let constraints = collect_boundary_continuity_constraints(
                existing,
                &curves,
                continuity,
                spec.tolerance_mm,
            )?;
            (existing.model.clone(), constraints)
        }
        None => (BrepModel::new(), Vec::new()),
    };
    let fill_spec = BoundaryFillSpec {
        curves,
        tolerance: spec.tolerance_mm,
        adjacent_tangents,
    };
    let faces = fill_surface_g2(&mut model, &[], &fill_spec)?;
    let packed_faces = match target {
        Some(existing) => {
            let mut combined = existing.face_ids();
            for fid in faces {
                if !combined.contains(&fid) {
                    combined.push(fid);
                }
            }
            combined
        }
        None => faces,
    };
    pack_faces_into_open_shell_solid(&model, &packed_faces, origin)
}

/// Mutually trims all faces of `target` against all faces of `tool` using `trim_mutual_surfaces`.
pub fn kernel_surface_trim(
    target: &KernelSolid,
    tool: &KernelSolid,
    spec: &SurfaceTrimSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let target_faces = copy_body_faces_into_model(target, &mut work, tmp_shell)?;
    if target_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface_trim target body has no faces".to_string(),
        ));
    }
    let tool_faces = copy_body_faces_into_model(tool, &mut work, tmp_shell)?;
    if tool_faces.is_empty() {
        return Err(FeatureError::NonManifold(
            "surface_trim tool body has no faces".to_string(),
        ));
    }
    let is_no_intersection = |err: &BrepError| -> bool {
        matches!(
            err,
            BrepError::DegenerateTopology(msg) if msg.contains("no 1D intersection curve")
        )
    };
    let mut any_trimmed = false;
    let mut active_targets = target_faces.clone();
    for &fb in &tool_faces {
        let mut next_targets = Vec::with_capacity(active_targets.len());
        for fa in active_targets {
            match trim_mutual_surfaces(
                &mut work,
                fa,
                fb,
                spec.keep_target_positive,
                spec.keep_tool_positive,
                spec.tolerance_mm,
            ) {
                Ok((kept_a, _kept_b)) => {
                    any_trimmed = true;
                    next_targets.extend(kept_a);
                }
                Err(ref err) if is_no_intersection(err) => {
                    next_targets.push(fa);
                }
                Err(err) => return Err(err.into()),
            }
        }
        active_targets = next_targets;
    }
    if spec.keep_tool {
        let mut active_tools = tool_faces;
        for &fa in &target_faces {
            let mut next_tools = Vec::with_capacity(active_tools.len());
            for fb in active_tools {
                match trim_mutual_surfaces(
                    &mut work,
                    fa,
                    fb,
                    spec.keep_target_positive,
                    spec.keep_tool_positive,
                    spec.tolerance_mm,
                ) {
                    Ok((_kept_a, kept_b)) => {
                        any_trimmed = true;
                        next_tools.extend(kept_b);
                    }
                    Err(ref err) if is_no_intersection(err) => {
                        next_tools.push(fb);
                    }
                    Err(err) => return Err(err.into()),
                }
            }
            active_tools = next_tools;
        }
        active_targets.extend(active_tools);
    }
    if !any_trimmed {
        return Err(FeatureError::NonManifold(
            "surface_trim found no 1D intersection curve between target and tool faces".to_string(),
        ));
    }
    let final_faces = if active_targets.len() > 1 {
        let sew_cfg = SewConfig {
            max_tolerance: spec.tolerance_mm.max(1e-5),
            ..SewConfig::default()
        };
        let sew_rep = sew_faces(&mut work, &active_targets, &sew_cfg)?;
        let mut sewn = Vec::new();
        for sh_id in &sew_rep.open_shells {
            if let Some(sh) = work.shells.get(*sh_id) {
                sewn.extend_from_slice(&sh.faces);
            }
        }
        for s_id in &sew_rep.solids {
            if let Some(s) = work.solids.get(*s_id)
                && let Some(sh) = work.shells.get(s.outer_shell)
            {
                sewn.extend_from_slice(&sh.faces);
            }
        }
        if sewn.is_empty() {
            active_targets
                .into_iter()
                .filter(|fid| work.faces.contains(*fid))
                .collect()
        } else {
            sewn
        }
    } else {
        active_targets
    };
    pack_faces_into_open_shell_solid(&work, &final_faces, origin)
}

/// Extends `face_id` on `target` along `spec.side` by `spec.distance_mm`.
pub fn kernel_surface_extend(
    target: &KernelSolid,
    face_id: FaceId,
    spec: &SurfaceExtendSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut work = target.model.clone();
    let ext_fid = extend_surface(
        &mut work,
        face_id,
        to_cadr_extend_side(spec.side),
        spec.distance_mm,
    )?;

    // For a single-face NURBS open shell, re-interpolate the extended surface onto a clean
    // uniform `[0, 1] x [0, 1]` parameterization so downstream thickening/trimming avoids
    // multi-knot domain overshoot.
    if target.face_ids().len() == 1
        && let Some(ext_face) = work.faces.get(ext_fid)
        && let Surface::Nurbs(ref ns) = ext_face.surface
    {
        let (u0, u1) = ns.domain_u();
        let (v0, v1) = ns.domain_v();
        let nu = ns.num_u().clamp(4, 17);
        let nv = ns.num_v().clamp(4, 17);
        let mut grid = Vec::with_capacity(nu);
        for iu in 0..nu {
            let u = u0 + (u1 - u0) * (iu as f64 / (nu - 1) as f64);
            let mut row = Vec::with_capacity(nv);
            for iv in 0..nv {
                let v = v0 + (v1 - v0) * (iv as f64 / (nv - 1) as f64);
                row.push(ns.eval(u, v).map_err(BrepError::from)?);
            }
            grid.push(row);
        }
        let deg_u = ns.degree_u().min(nu - 1);
        let deg_v = ns.degree_v().min(nv - 1);
        let smooth = NurbsSurface::interpolate(&grid, deg_u, deg_v).map_err(BrepError::from)?;
        return build_open_nurbs_face_solid(smooth, origin);
    }

    let mut final_faces = Vec::new();
    for fid in target.face_ids() {
        if fid == face_id {
            final_faces.push(ext_fid);
        } else {
            final_faces.push(fid);
        }
    }
    pack_faces_into_open_shell_solid(&work, &final_faces, origin)
}

/// Knits faces from `sources` via `knit_faces`; returns `(body, is_closed_solid, history)`.
///
/// Upgrades to a validated watertight closed solid when `report.free_edges.is_empty()` and a
/// single closed solid is produced.
pub fn kernel_surface_knit(
    sources: &[&KernelSolid],
    spec: &SurfaceKnitSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, bool, EvolutionHistory), FeatureError> {
    if sources.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "surface_knit requires at least one source body".to_string(),
        ));
    }
    let mut work = BrepModel::new();
    let (_, tmp_shell) = work.create_solid_shell();
    let mut all_faces = Vec::new();
    for src in sources {
        all_faces.extend(copy_body_faces_into_model(src, &mut work, tmp_shell)?);
    }
    let sew_cfg = SewConfig {
        max_tolerance: spec.tolerance_mm,
        ..SewConfig::default()
    };
    let report = knit_faces(&mut work, &all_faces, &sew_cfg, spec.fill_holes)?;
    if report.free_edges.is_empty() && report.solids.len() == 1 {
        let solid_id = report.solids[0];
        let ks = KernelSolid::new(work, solid_id)?;
        ks.validate()?;
        let mut hist = EvolutionHistory::new();
        enrich_step_history(None, None, &ks, origin, HistoryRoleKind::Surface, &mut hist)?;
        return Ok((ks, true, hist));
    }

    let mut open_faces = Vec::new();
    for sh_id in &report.open_shells {
        if let Some(sh) = work.shells.get(*sh_id) {
            open_faces.extend_from_slice(&sh.faces);
        }
    }
    if open_faces.is_empty() {
        open_faces = all_faces
            .into_iter()
            .filter(|fid| work.faces.contains(*fid))
            .collect();
    }
    let (ks, hist) = pack_faces_into_open_shell_solid(&work, &open_faces, origin)?;
    Ok((ks, false, hist))
}
