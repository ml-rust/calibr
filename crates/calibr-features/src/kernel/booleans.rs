//! Boolean, fillet, chamfer, shell, draft, rib, sweep/loft solid, and helix thread ops.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, Curve, Curve2d, EdgeEvolution, EdgeId, EdgeSignature,
    EvolutionHistory, EvolutionKind, ExtrudeConfig, FaceEvolution, FaceId, FaceSignature,
    NurbsLoftSpec, NurbsSweepSpec, OriginFeature, PathChain, Profile2d, ProfileLoop2d, RadiusLaw,
    ShellOffsetConfig, SolidId, Surface, TopoTag, VertexEvolution, VertexId, VertexSignature,
    boolean_solids, chamfer_edges, fillet_edges, fillet_edges_variable, loft_nurbs_solid,
    shell_solid, sweep_nurbs_solid, sweep_profile_along_chain,
};
use cadr::nurbs::{NurbsCurve, NurbsSurface};

use crate::error::FeatureError;
use crate::spec::{
    DraftSpec, FilletRadiusLaw, HelixThreadSpec, NurbsLoftFeatureSpec, NurbsSweepFeatureSpec,
    RibSide, RibSpec,
};

use super::fallback::{
    boolean_solids_perturbed_fallback, chamfer_vertex_disjoint_batches, finalize_boolean_output,
};
use super::helpers::{
    add3, build_closed_nurbs_curve, build_spine_nurbs_curve, check_finite3, cross3, dot3, neg3,
    norm3, normalize3, orthonormal_basis_from_normal, project_uv, scale3, solve_3x3_planes, sub3,
    to_cadr_end_condition, to_cadr_radius_law,
};
use super::primitives::kernel_extrude;
use super::sheet_metal::vpt;
use super::solid::{KernelSolid, shift_profile_along_normal};
use super::transform::{
    KernelTransform, build_transform_history, collect_adjacency, transform_solid,
};

/// Applies a solid Boolean operation (`Union`, `Difference`, `Intersection`) producing one solid.
pub fn kernel_boolean(
    a: &KernelSolid,
    b: &KernelSolid,
    op: BooleanOp,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let (mut solids, hist) = kernel_boolean_multi(a, b, op)?;
    if solids.len() != 1 {
        return Err(FeatureError::NonManifold(format!(
            "boolean operation expected 1 solid, got {}",
            solids.len()
        )));
    }
    let solid = solids.pop().ok_or_else(|| {
        FeatureError::NonManifold("boolean operation produced empty solid list".to_string())
    })?;
    Ok((solid, hist))
}

/// Applies a solid Boolean operation returning one or more disjoint manifold [`KernelSolid`]s.
pub fn kernel_boolean_multi(
    a: &KernelSolid,
    b: &KernelSolid,
    op: BooleanOp,
) -> Result<(Vec<KernelSolid>, EvolutionHistory), FeatureError> {
    match boolean_solids(&a.model, a.solid, &b.model, b.solid, op) {
        Ok((out_model, hist)) => finalize_boolean_output(out_model, hist),
        Err(orig_err @ BrepError::BooleanError(_)) => {
            boolean_solids_perturbed_fallback(a, b, op, orig_err)
        }
        Err(other) => Err(other.into()),
    }
}

/// Applies constant-radius rolling-ball edge fillets of `radius` to `edges` of `target`.
pub fn kernel_fillet(
    target: &KernelSolid,
    edges: &[EdgeId],
    radius: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    let (solid, hist) = fillet_edges(&mut model, target.solid, edges, radius)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Applies asymmetric setback chamfers `(d1, d2)` to `edges` of `target`.
pub fn kernel_chamfer(
    target: &KernelSolid,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    match chamfer_edges(&mut model, target.solid, edges, d1, d2) {
        Ok((solid, hist)) => {
            let ks = KernelSolid::new(model, solid)?;
            ks.validate()?;
            Ok((ks, hist))
        }
        Err(BrepError::BooleanError(msg))
            if edges.len() > 1 && msg.contains("expected 1 solid from chamfer") =>
        {
            chamfer_vertex_disjoint_batches(target, edges, d1, d2)
                .map_err(|_| FeatureError::Kernel(BrepError::BooleanError(msg)))
        }
        Err(err) => Err(FeatureError::Kernel(err)),
    }
}

/// Shells `target` into a thin-walled solid of wall `thickness` (positive inward, negative
/// outward), optionally opening `open_faces`.
pub fn kernel_shell(
    target: &KernelSolid,
    thickness: f64,
    open_faces: &[FaceId],
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = target.model.clone();
    let cfg = ShellOffsetConfig::default();
    let (solid, hist) = shell_solid(&mut model, target.solid, thickness, open_faces, &cfg)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Applies constant- or variable-radius rolling-ball fillets to `edge_laws` of `target`.
pub fn kernel_variable_fillet(
    target: &KernelSolid,
    edge_laws: &[(EdgeId, FilletRadiusLaw)],
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mapped: Vec<(EdgeId, RadiusLaw)> = edge_laws
        .iter()
        .map(|(eid, law)| (*eid, to_cadr_radius_law(law)))
        .collect();
    let mut model = target.model.clone();
    let (solid, hist) = fillet_edges_variable(&mut model, target.solid, &mapped)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Sweeps a closed NURBS profile along a 3D NURBS spine into a validated [`KernelSolid`].
pub fn kernel_nurbs_sweep(
    spec: &NurbsSweepFeatureSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let profile = build_closed_nurbs_curve(&spec.profile)?;
    let spine = build_spine_nurbs_curve(&spec.spine_points, spec.closed_spine)?;
    let nurbs_spec = NurbsSweepSpec {
        profile,
        spine,
        spine_samples: spec.spine_samples,
    };
    let mut model = BrepModel::new();
    let (solid, hist) = sweep_nurbs_solid(&mut model, &nurbs_spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Sweeps a closed 2D [`Profile2d`] along a composite [`PathChain`] spine into `model`,
/// returning the created [`SolidId`] and [`EvolutionHistory`].
pub fn kernel_sweep_profile_along_chain(
    model: &mut BrepModel,
    profile: &Profile2d,
    spine: &PathChain,
    samples_per_segment: usize,
) -> Result<(SolidId, EvolutionHistory), FeatureError> {
    Ok(sweep_profile_along_chain(
        model,
        profile,
        spine,
        samples_per_segment,
    )?)
}

/// Sweeps a closed 2D [`Profile2d`] along a composite [`PathChain`] spine into a validated
/// [`KernelSolid`] and [`EvolutionHistory`].
pub(crate) fn kernel_sweep_profile_chain_solid(
    profile: &Profile2d,
    spine: &PathChain,
    samples_per_segment: usize,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut model = BrepModel::new();
    let (solid, hist) =
        kernel_sweep_profile_along_chain(&mut model, profile, spine, samples_per_segment)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Lofts a closed manifold NURBS solid through ordered closed 3D sections and optional guide rails.
pub fn kernel_nurbs_loft(
    spec: &NurbsLoftFeatureSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if spec.sections.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "NURBS loft requires at least 2 sections, got {}",
            spec.sections.len()
        )));
    }
    let mut sections = Vec::with_capacity(spec.sections.len());
    for sec in &spec.sections {
        sections.push(build_closed_nurbs_curve(sec)?);
    }
    let mut guides = Vec::with_capacity(spec.guides.len());
    for guide_pts in &spec.guides {
        guides.push(build_spine_nurbs_curve(guide_pts, false)?);
    }
    let nurbs_spec = NurbsLoftSpec {
        sections,
        start_condition: to_cadr_end_condition(spec.start_condition),
        end_condition: to_cadr_end_condition(spec.end_condition),
        guides,
    };
    let mut model = BrepModel::new();
    let (solid, hist) = loft_nurbs_solid(&mut model, &nurbs_spec)?;
    let ks = KernelSolid::new(model, solid)?;
    ks.validate()?;
    Ok((ks, hist))
}

/// Applies a planar face draft angle along `pull_direction` relative to `neutral_origin`
/// on `draft_face_ids` (or all planar side faces perpendicular to `pull_direction` when empty).
pub fn kernel_draft(
    target: &KernelSolid,
    spec: &DraftSpec,
    neutral_origin: [f64; 3],
    pull_direction: [f64; 3],
    draft_face_ids: &[FaceId],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !spec.angle_deg.is_finite() || spec.angle_deg.abs() >= 89.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "draft angle_deg must be finite and in (-89, 89), got {}",
            spec.angle_deg
        )));
    }
    check_finite3(neutral_origin, "draft neutral plane origin")?;
    let d_hat = normalize3(pull_direction, "draft pull direction")?;

    if spec.angle_deg.abs() <= 1e-9 {
        return transform_solid(target, &KernelTransform::identity(), origin);
    }

    let all_faces = target.face_ids();
    let draft_set: BTreeSet<FaceId> = if draft_face_ids.is_empty() {
        let mut auto = BTreeSet::new();
        for &fid in &all_faces {
            if let Ok((_, n)) = target.face_plane_info(fid)
                && dot3(n, d_hat).abs() <= 1e-3
            {
                auto.insert(fid);
            }
        }
        auto
    } else {
        let mut sel = BTreeSet::new();
        for &fid in draft_face_ids {
            let _ = target.face_plane_info(fid)?;
            sel.insert(fid);
        }
        sel
    };

    if draft_set.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "draft found no planar side faces to taper".to_string(),
        ));
    }

    let alpha = spec.angle_deg.to_radians();
    let (sin_a, cos_a) = alpha.sin_cos();

    // Compute updated (plane_origin, outward_normal, d = n . origin) for every planar face.
    let mut new_planes: BTreeMap<FaceId, ([f64; 3], [f64; 3], f64)> = BTreeMap::new();
    for &fid in &all_faces {
        let (orig, n_f) = target.face_plane_info(fid)?;
        if draft_set.contains(&fid) {
            let nd = dot3(n_f, d_hat);
            let u_raw = sub3(d_hat, scale3(n_f, nd));
            let u_hat = normalize3(u_raw, "draft face tilt vector")?;
            let n_new = normalize3(
                add3(scale3(n_f, cos_a), scale3(u_hat, sin_a)),
                "drafted face normal",
            )?;
            // Point on the hinge line intersecting original face plane and neutral plane.
            let t_hat = normalize3(cross3(d_hat, n_f), "draft hinge line")?;
            let hinge_pt = solve_3x3_planes(
                n_f,
                dot3(n_f, orig),
                d_hat,
                dot3(d_hat, neutral_origin),
                t_hat,
                dot3(t_hat, orig),
            )
            .ok_or_else(|| {
                FeatureError::InvalidParameter(format!(
                    "draft face {fid:?} is parallel to the neutral plane"
                ))
            })?;
            new_planes.insert(fid, (hinge_pt, n_new, dot3(n_new, hinge_pt)));
        } else {
            new_planes.insert(fid, (orig, n_f, dot3(n_f, orig)));
        }
    }

    let adj = collect_adjacency(target)?;
    let old_verts = target.vertex_ids();
    let old_edges = target.edge_ids();

    let mut new_v_pts: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for &vid in &old_verts {
        let old_pt = vpt(&target.model, vid)?;
        let Some(inc_f) = adj.vertex_faces.get(&vid) else {
            new_v_pts.insert(vid, old_pt);
            continue;
        };
        if inc_f.iter().all(|fid| !draft_set.contains(fid))
            || dot3(sub3(old_pt, neutral_origin), d_hat).abs() <= 1e-9
        {
            new_v_pts.insert(vid, old_pt);
            continue;
        }
        let inc_list: Vec<FaceId> = inc_f.iter().copied().collect();
        let mut best_triple: Option<(f64, [f64; 3])> = None;
        for i in 0..inc_list.len() {
            for j in (i + 1)..inc_list.len() {
                for k in (j + 1)..inc_list.len() {
                    let (_, n1, d1) = new_planes[&inc_list[i]];
                    let (_, n2, d2) = new_planes[&inc_list[j]];
                    let (_, n3, d3) = new_planes[&inc_list[k]];
                    let det = dot3(n1, cross3(n2, n3)).abs();
                    if det > 1e-8
                        && best_triple.is_none_or(|(best_det, _)| det > best_det)
                        && let Some(pt) = solve_3x3_planes(n1, d1, n2, d2, n3, d3)
                    {
                        best_triple = Some((det, pt));
                    }
                }
            }
        }
        let Some((_, solved_pt)) = best_triple else {
            return Err(FeatureError::NonManifold(format!(
                "draft vertex {vid:?} cannot be resolved from incident planes"
            )));
        };
        for &fid in &inc_list {
            let (_, n_k, d_k) = new_planes[&fid];
            if (dot3(n_k, solved_pt) - d_k).abs() > 1e-4 {
                return Err(FeatureError::NonManifold(format!(
                    "draft angle produces over-constrained non-coincident vertex {vid:?}"
                )));
            }
        }
        new_v_pts.insert(vid, solved_pt);
    }

    // Rebuild BrepModel with updated vertices, line edges, and drafted planar faces.
    let mut dst = BrepModel::new();
    let (new_solid, new_shell) = dst.create_solid_shell();
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut f_map: BTreeMap<FaceId, FaceId> = BTreeMap::new();

    for &old_vid in &old_verts {
        let new_vid = dst.add_vertex(new_v_pts[&old_vid])?;
        v_map.insert(old_vid, new_vid);
    }

    for &old_eid in &old_edges {
        let old_e = target
            .model
            .edges
            .get(old_eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
        let ns = v_map[&old_e.start];
        let ne = v_map[&old_e.end];
        let ps = vpt(&dst, ns)?;
        let pe = vpt(&dst, ne)?;
        let dir = sub3(pe, ps);
        let len = norm3(dir);
        if !len.is_finite() || len <= 1e-6 {
            return Err(FeatureError::NonManifold(format!(
                "draft collapsed edge {old_eid:?} to length {len}"
            )));
        }
        let new_eid = dst.add_edge(ns, ne, Curve::line(ps, dir)?, (0.0, len));
        e_map.insert(old_eid, new_eid);
    }

    for &old_fid in &all_faces {
        let old_face = target
            .model
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let (p_orig, n_new, _) = new_planes[&old_fid];
        let (u_axis, _) = orthonormal_basis_from_normal(n_new)?;
        let surf = Surface::plane_with_u(p_orig, n_new, u_axis)?;

        let outer_ces = target.model.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce =
                target.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
            mapped_outer.push((e_map[&ce.edge], ce.sense, None));
        }

        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            let ces = target.model.loop_coedges(in_lid)?;
            let mut inner_vec = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = target.model.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                inner_vec.push((e_map[&ce.edge], ce.sense, None));
            }
            mapped_inners.push(inner_vec);
        }

        let new_fid =
            dst.add_face_with_loops(new_shell, surf, true, &mapped_outer, &mapped_inners)?;
        f_map.insert(old_fid, new_fid);
    }

    let out = KernelSolid::new(dst, new_solid)?;
    out.validate()?;
    let hist = build_transform_history(target, &out, &f_map, &e_map, &v_map, origin)?;
    Ok((out, hist))
}

/// Builds a structural rib/web solid from `spec` on `resolved_plane`, unions it into
/// `target_solid`, and returns the combined solid and Boolean evolution history.
pub fn kernel_rib(
    target_solid: &KernelSolid,
    spec: &RibSpec,
    resolved_plane: &crate::spec::SketchPlaneSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory, EvolutionHistory), FeatureError> {
    if !spec.thickness_mm.is_finite() || spec.thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "rib thickness_mm must be finite and positive, got {}",
            spec.thickness_mm
        )));
    }
    if spec.profile_points_uv_mm.len() < 2 {
        return Err(FeatureError::InvalidParameter(format!(
            "rib profile requires at least 2 points, got {}",
            spec.profile_points_uv_mm.len()
        )));
    }
    let sp = resolved_plane.to_sketch_plane()?;
    let plane_origin = sp.origin;
    let u_axis = sp.u_axis;
    let v_axis = sp.v_axis;

    let poly_uv = close_rib_profile_polygon(
        target_solid,
        &spec.profile_points_uv_mm,
        spec.extrude_dir_uv,
        plane_origin,
        u_axis,
        v_axis,
    )?;

    let outer = ProfileLoop2d::polygon(&poly_uv)?;
    let base_prof = Profile2d::new(plane_origin, u_axis, v_axis, outer, Vec::new())?;
    let (extrude_prof, symmetric) = match spec.side {
        RibSide::MidPlane => (base_prof, true),
        RibSide::Positive => (base_prof, false),
        RibSide::Negative => (
            shift_profile_along_normal(&base_prof, -spec.thickness_mm)?,
            false,
        ),
    };

    let (rib_solid, rib_hist) = kernel_extrude(
        &extrude_prof,
        ExtrudeConfig::new(spec.thickness_mm, symmetric, origin),
    )?;
    let (out_solid, bool_hist) = kernel_boolean(target_solid, &rib_solid, BooleanOp::Union)?;
    out_solid.validate()?;
    Ok((out_solid, rib_hist, bool_hist))
}

fn close_rib_profile_polygon(
    target_solid: &KernelSolid,
    pts: &[[f64; 2]],
    extrude_dir_uv: Option<[f64; 2]>,
    plane_origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut clean = pts.to_vec();
    if clean.len() >= 3
        && let (Some(&first), Some(&last)) = (clean.first(), clean.last())
        && (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-6
    {
        clean.pop();
        return orient_polygon_ccw(clean);
    }

    // Project target solid bounding box corners onto the rib plane to locate body support.
    let (bb_min, bb_max) = target_solid.bounding_box()?;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &x in &[bb_min[0], bb_max[0]] {
        for &y in &[bb_min[1], bb_max[1]] {
            for &z in &[bb_min[2], bb_max[2]] {
                let uv = project_uv([x, y, z], plane_origin, u_axis, v_axis);
                u_min = u_min.min(uv[0]);
                u_max = u_max.max(uv[0]);
                v_min = v_min.min(uv[1]);
                v_max = v_max.max(uv[1]);
            }
        }
    }
    if clean.len() == 2 {
        let p0 = clean[0];
        let p1 = clean[1];
        let du = (p1[0] - p0[0]).abs();
        let dv = (p1[1] - p0[1]).abs();
        if du > 1e-6 && dv > 1e-6 {
            // Diagonal gusset rib: pick the right-angle closing corner closest to target body faces.
            let c1 = [p0[0], p1[1]];
            let c2 = [p1[0], p0[1]];
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let corner = if let Some(dir) = extrude_dir_uv {
                let d1 = (c1[0] - mid[0]) * dir[0] + (c1[1] - mid[1]) * dir[1];
                let d2 = (c2[0] - mid[0]) * dir[0] + (c2[1] - mid[1]) * dir[1];
                if d1 >= d2 { c1 } else { c2 }
            } else {
                let to_3d = |uv: [f64; 2]| -> [f64; 3] {
                    [
                        plane_origin[0] + uv[0] * u_axis[0] + uv[1] * v_axis[0],
                        plane_origin[1] + uv[0] * u_axis[1] + uv[1] * v_axis[1],
                        plane_origin[2] + uv[0] * u_axis[2] + uv[1] * v_axis[2],
                    ]
                };
                let d1 = min_dist_to_solid_faces(target_solid, to_3d(c1));
                let d2 = min_dist_to_solid_faces(target_solid, to_3d(c2));
                if d1 <= d2 { c1 } else { c2 }
            };
            return orient_polygon_ccw(vec![p0, p1, corner]);
        }
    }

    // Horizontal, vertical, or multi-segment open polyline: project ends along `extrude_dir_uv`
    // (defaulting to `[0, -1]`) down to the body bounding-box boundary.
    let dir = extrude_dir_uv.unwrap_or([0.0, -1.0]);
    let dlen = dir[0].hypot(dir[1]);
    if !dlen.is_finite() || dlen <= 1e-12 {
        return Err(FeatureError::InvalidParameter(
            "rib extrude_dir_uv must be non-zero".to_string(),
        ));
    }
    let dir_u = [dir[0] / dlen, dir[1] / dlen];
    let first = clean[0];
    let last = clean[clean.len() - 1];
    let ext_dist = ((u_max - u_min).hypot(v_max - v_min)).max(1.0);
    let proj_end = |p: [f64; 2]| -> [f64; 2] {
        let mut t = ext_dist;
        if dir_u[0] < -1e-9 {
            t = t.min(((u_min - p[0]) / dir_u[0]).max(0.0));
        } else if dir_u[0] > 1e-9 {
            t = t.min(((u_max - p[0]) / dir_u[0]).max(0.0));
        }
        if dir_u[1] < -1e-9 {
            t = t.min(((v_min - p[1]) / dir_u[1]).max(0.0));
        } else if dir_u[1] > 1e-9 {
            t = t.min(((v_max - p[1]) / dir_u[1]).max(0.0));
        }
        [p[0] + t * dir_u[0], p[1] + t * dir_u[1]]
    };
    clean.push(proj_end(last));
    clean.push(proj_end(first));
    orient_polygon_ccw(clean)
}

fn min_dist_to_solid_faces(solid: &KernelSolid, pt: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for fid in solid.face_ids() {
        if let Ok(sig) = solid.face_signature(fid) {
            best = best.min(norm3(sub3(sig.centroid, pt)));
        }
    }
    for vid in solid.vertex_ids() {
        if let Ok(v) = vpt(&solid.model, vid) {
            best = best.min(norm3(sub3(v, pt)));
        }
    }
    best
}

fn orient_polygon_ccw(mut pts: Vec<[f64; 2]>) -> Result<Vec<[f64; 2]>, FeatureError> {
    if pts.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "closed rib polygon requires at least 3 vertices".to_string(),
        ));
    }
    let mut area2 = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area2 += a[0] * b[1] - a[1] * b[0];
    }
    if area2.abs() <= 1e-9 {
        return Err(FeatureError::InvalidParameter(
            "rib profile polygon has zero area".to_string(),
        ));
    }
    if area2 < 0.0 {
        pts.reverse();
    }
    Ok(pts)
}

/// Sweeps a parametric helical thread solid along a cylindrical axis in the radial-axial frame
/// with optional 3D-printing radial and axial clearance adjustments.
///
/// When `spec.cut` is `true` (internal thread cutter), effective major/minor radii expand by
/// `+radial_mm` and groove width widens by `+axial_mm` (clamped strictly below pitch). When
/// `spec.cut` is `false` (external bolt tooth), radii shrink by `-radial_mm` and tooth width
/// narrows by `-axial_mm` (clamped against collapse).
pub fn kernel_helix_thread(
    spec: &HelixThreadSpec,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    check_finite3(spec.axis_origin_mm, "helix axis_origin_mm")?;
    let a_hat = normalize3(spec.axis_dir, "helix axis_dir")?;
    if !spec.pitch_mm.is_finite() || spec.pitch_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix pitch_mm must be finite and positive, got {}",
            spec.pitch_mm
        )));
    }
    if !spec.turns.is_finite() || spec.turns <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix turns must be finite and positive, got {}",
            spec.turns
        )));
    }
    if !spec.minor_radius_mm.is_finite() || spec.minor_radius_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix minor_radius_mm must be finite and positive, got {}",
            spec.minor_radius_mm
        )));
    }
    if !spec.major_radius_mm.is_finite() || spec.major_radius_mm <= spec.minor_radius_mm {
        return Err(FeatureError::InvalidParameter(format!(
            "helix major_radius_mm ({}) must exceed minor_radius_mm ({})",
            spec.major_radius_mm, spec.minor_radius_mm
        )));
    }

    let (radial_clr, axial_clr) = spec.clearance.clearances_mm();
    if !radial_clr.is_finite() || radial_clr < 0.0 || !axial_clr.is_finite() || axial_clr < 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix clearance offsets must be finite and non-negative, got ({radial_clr}, {axial_clr})"
        )));
    }

    let nom_depth = spec.major_radius_mm - spec.minor_radius_mm;
    if nom_depth <= 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "helix thread depth ({nom_depth}) is too small"
        )));
    }

    // True 60-degree ISO/Unified trapezoidal thread profile:
    // crest flat = pitch / 8, 30-degree flank half-angle -> flank run = depth * tan(30 deg).
    let w_crest_nom = 0.125 * spec.pitch_mm;
    let nom_flank_run = nom_depth / 3.0_f64.sqrt();
    let tooth_width_nom = w_crest_nom + 2.0 * nom_flank_run;
    if !tooth_width_nom.is_finite() || tooth_width_nom >= spec.pitch_mm {
        return Err(FeatureError::InvalidParameter(format!(
            "helix 60-degree trapezoidal thread profile self-intersects: tooth_width ({tooth_width_nom:.6} mm) >= pitch ({:.6} mm)",
            spec.pitch_mm
        )));
    }

    let min_rad = 1e-4_f64;
    let (eff_minor, eff_major) = if spec.cut {
        (
            spec.minor_radius_mm + radial_clr,
            spec.major_radius_mm + radial_clr,
        )
    } else {
        let r_min = (spec.minor_radius_mm - radial_clr).max(min_rad);
        let r_maj = (spec.major_radius_mm - radial_clr).max(r_min + min_rad);
        (r_min, r_maj)
    };
    let eff_depth = eff_major - eff_minor;
    let eff_flank_run = eff_depth / 3.0_f64.sqrt();

    let min_crest = (1e-4 * spec.pitch_mm).min(0.25 * w_crest_nom);
    let min_flank = (1e-4 * spec.pitch_mm).min(0.25 * eff_flank_run);
    let (w_crest, w_root) = if spec.cut {
        let pitch_gap = (1e-4 * spec.pitch_mm).min(0.25 * (spec.pitch_mm - tooth_width_nom));
        let max_root = spec.pitch_mm - pitch_gap.max(1e-6 * spec.pitch_mm);
        let root = (tooth_width_nom + axial_clr).min(max_root);
        let crest = (w_crest_nom + axial_clr)
            .min(root - 2.0 * min_flank)
            .max(min_crest);
        (crest, root)
    } else {
        let crest = (w_crest_nom - axial_clr).max(min_crest);
        let min_root = crest + 2.0 * min_flank;
        let root = (tooth_width_nom - axial_clr)
            .max(min_root)
            .min(spec.pitch_mm - 1e-4 * spec.pitch_mm);
        (crest, root)
    };

    let (e1, e2) = orthonormal_basis_from_normal(a_hat)?;
    let n_stations = if spec.spine_samples == 0 {
        ((spec.turns * 48.0).ceil() as usize).max(32)
    } else {
        spec.spine_samples.max(8)
    };
    let hand = if spec.right_handed { 1.0 } else { -1.0 };
    let half_root = 0.5 * w_root;
    let half_crest = 0.5 * w_crest;
    let trap_knots = vec![0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];

    let eval_trap = |u_frac: f64, reverse_loop: bool| -> [[f64; 3]; 5] {
        let theta = hand * TAU * spec.turns * u_frac;
        let z = spec.pitch_mm * spec.turns * u_frac;
        let (sin_t, cos_t) = theta.sin_cos();
        let e_r = [
            cos_t * e1[0] + sin_t * e2[0],
            cos_t * e1[1] + sin_t * e2[1],
            cos_t * e1[2] + sin_t * e2[2],
        ];
        let pt = |r: f64, dz: f64| -> [f64; 3] {
            [
                spec.axis_origin_mm[0] + r * e_r[0] + (z + dz) * a_hat[0],
                spec.axis_origin_mm[1] + r * e_r[1] + (z + dz) * a_hat[1],
                spec.axis_origin_mm[2] + r * e_r[2] + (z + dz) * a_hat[2],
            ]
        };
        let p0 = pt(eff_minor, -half_root);
        let p1 = pt(eff_major, -half_crest);
        let p2 = pt(eff_major, half_crest);
        let p3 = pt(eff_minor, half_root);
        if reverse_loop {
            [p0, p3, p2, p1, p0]
        } else {
            [p0, p1, p2, p3, p0]
        }
    };

    // Choose loop traversal direction so each side patch's surface normal `(dS/du x dS/dv)` points outward.
    let s0_fwd = eval_trap(0.0, false);
    let s1_fwd = eval_trap(1.0 / (n_stations as f64), false);
    let crest_u = sub3(s0_fwd[2], s0_fwd[1]);
    let crest_v = sub3(s1_fwd[2], s0_fwd[2]);
    let reverse_loop = dot3(cross3(crest_u, crest_v), e1) < 0.0;

    let mut sections = Vec::with_capacity(n_stations + 1);
    for k in 0..=n_stations {
        let u_frac = (k as f64) / (n_stations as f64);
        let corners = eval_trap(u_frac, reverse_loop);
        let ctrl: Vec<[f64; 4]> = corners.iter().map(|&p| [p[0], p[1], p[2], 1.0]).collect();
        sections.push(NurbsCurve::new(1, trap_knots.clone(), ctrl).map_err(BrepError::from)?);
    }

    let surf =
        NurbsSurface::interpolate_g2(&sections, None, None, None, None).map_err(BrepError::from)?;
    let deg_v = surf.degree_v();
    let knots_v = surf.knots_v().to_vec();
    let num_v = surf.num_v();
    let (v0, v1) = surf.domain_v();
    let v_span = v1 - v0;
    let ctrl_all = surf.control_points();

    let mut patches = Vec::with_capacity(4);
    for i in 0..4 {
        let mut patch_ctrl = Vec::with_capacity(2 * num_v);
        patch_ctrl.extend_from_slice(&ctrl_all[i * num_v..(i + 1) * num_v]);
        patch_ctrl.extend_from_slice(&ctrl_all[(i + 1) * num_v..(i + 2) * num_v]);
        let patch = NurbsSurface::new(
            1,
            deg_v,
            vec![0.0, 0.0, 1.0, 1.0],
            knots_v.clone(),
            2,
            num_v,
            patch_ctrl,
        )
        .map_err(BrepError::from)?;
        patches.push(patch);
    }

    let mut model = BrepModel::new();
    let (solid_id, shell_id) = model.create_solid_shell();

    let mut bot_pts = [[0.0_f64; 3]; 4];
    let mut top_pts = [[0.0_f64; 3]; 4];
    let mut bot_verts = Vec::with_capacity(4);
    let mut top_verts = Vec::with_capacity(4);
    let mut e_rails = Vec::with_capacity(4);

    for i in 0..4 {
        let bp = patches[i].eval(0.0, v0).map_err(BrepError::from)?;
        let tp = patches[i].eval(0.0, v1).map_err(BrepError::from)?;
        bot_pts[i] = bp;
        top_pts[i] = tp;
        bot_verts.push(model.add_vertex(bp)?);
        top_verts.push(model.add_vertex(tp)?);
    }

    for i in 0..4 {
        let iso = patches[i].isocurve_u(0.0).map_err(BrepError::from)?;
        e_rails.push(model.add_edge(bot_verts[i], top_verts[i], Curve::Nurbs(iso), (v0, v1)));
    }

    let mut e_bot = Vec::with_capacity(4);
    let mut len_bot = [0.0_f64; 4];
    let mut e_top = Vec::with_capacity(4);
    let mut len_top = [0.0_f64; 4];
    for i in 0..4 {
        let next = (i + 1) % 4;
        let d_bot = sub3(bot_pts[next], bot_pts[i]);
        let l_bot = norm3(d_bot);
        if !l_bot.is_finite() || l_bot <= 1e-9 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread start section edge {i} collapsed (length {l_bot})"
            )));
        }
        len_bot[i] = l_bot;
        e_bot.push(model.add_edge(
            bot_verts[i],
            bot_verts[next],
            Curve::line(bot_pts[i], d_bot)?,
            (0.0, l_bot),
        ));

        let d_top = sub3(top_pts[next], top_pts[i]);
        let l_top = norm3(d_top);
        if !l_top.is_finite() || l_top <= 1e-9 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread end section edge {i} collapsed (length {l_top})"
            )));
        }
        len_top[i] = l_top;
        e_top.push(model.add_edge(
            top_verts[i],
            top_verts[next],
            Curve::line(top_pts[i], d_top)?,
            (0.0, l_top),
        ));
    }

    let v_mid = 0.5 * (v0 + v1);
    let mut c_mid = [0.0_f64; 3];
    for patch in &patches {
        let cp = patch.eval(0.0, v_mid).map_err(BrepError::from)?;
        c_mid = add3(c_mid, scale3(cp, 0.25));
    }

    for (i, patch) in patches.into_iter().enumerate() {
        let next = (i + 1) % 4;
        let p_mid = patch.eval(0.5, v_mid).map_err(BrepError::from)?;
        let n_mid = patch.normal(0.5, v_mid).map_err(BrepError::from)?;
        if dot3(n_mid, sub3(p_mid, c_mid)) <= 0.0 {
            return Err(FeatureError::NonManifold(format!(
                "helix thread face {i} normal points inward"
            )));
        }
        let _ = model.add_face_with_loops(
            shell_id,
            Surface::Nurbs(patch),
            true,
            &[
                (
                    e_bot[i],
                    true,
                    Some(Curve2d::Line {
                        origin: [0.0, v0],
                        dir: [1.0 / len_bot[i], 0.0],
                    }),
                ),
                (
                    e_rails[next],
                    true,
                    Some(Curve2d::Line {
                        origin: [1.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
                (
                    e_top[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, v1],
                        dir: [1.0 / len_top[i], 0.0],
                    }),
                ),
                (
                    e_rails[i],
                    false,
                    Some(Curve2d::Line {
                        origin: [0.0, 0.0],
                        dir: [0.0, 1.0],
                    }),
                ),
            ],
            &[],
        )?;
    }

    // Bottom end cap at v = v0 (`e_bot` traversed in reverse: 0 -> 3 -> 2 -> 1 -> 0).
    let c_bot = scale3(
        add3(add3(bot_pts[0], bot_pts[1]), add3(bot_pts[2], bot_pts[3])),
        0.25,
    );
    let mut c_bot_in = [0.0_f64; 3];
    for eid in &e_rails {
        let p_in = model
            .edges
            .get(*eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing rail edge {eid:?}")))?
            .curve
            .try_eval(v0 + 0.05 * v_span)?;
        c_bot_in = add3(c_bot_in, scale3(p_in, 0.25));
    }
    let mut n_bot = normalize3(
        cross3(sub3(bot_pts[3], bot_pts[0]), sub3(bot_pts[2], bot_pts[0])),
        "helix bottom cap normal",
    )?;
    if dot3(n_bot, sub3(c_bot_in, c_bot)) > 0.0 {
        n_bot = neg3(n_bot);
    }
    let u_bot = normalize3(sub3(bot_pts[3], bot_pts[0]), "helix bottom cap u_axis")?;
    let plane_bot = Surface::plane_with_u(c_bot, n_bot, u_bot)?;
    let _ = model.add_face_with_loops(
        shell_id,
        plane_bot,
        true,
        &[
            (e_bot[3], false, None),
            (e_bot[2], false, None),
            (e_bot[1], false, None),
            (e_bot[0], false, None),
        ],
        &[],
    )?;

    // Top end cap at v = v1 (`e_top` traversed forward: 0 -> 1 -> 2 -> 3 -> 0).
    let c_top = scale3(
        add3(add3(top_pts[0], top_pts[1]), add3(top_pts[2], top_pts[3])),
        0.25,
    );
    let mut c_top_in = [0.0_f64; 3];
    for eid in &e_rails {
        let p_in = model
            .edges
            .get(*eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing rail edge {eid:?}")))?
            .curve
            .try_eval(v1 - 0.05 * v_span)?;
        c_top_in = add3(c_top_in, scale3(p_in, 0.25));
    }
    let mut n_top = normalize3(
        cross3(sub3(top_pts[1], top_pts[0]), sub3(top_pts[2], top_pts[0])),
        "helix top cap normal",
    )?;
    if dot3(n_top, sub3(c_top_in, c_top)) > 0.0 {
        n_top = neg3(n_top);
    }
    let u_top = normalize3(sub3(top_pts[1], top_pts[0]), "helix top cap u_axis")?;
    let plane_top = Surface::plane_with_u(c_top, n_top, u_top)?;
    let _ = model.add_face_with_loops(
        shell_id,
        plane_top,
        true,
        &[
            (e_top[0], true, None),
            (e_top[1], true, None),
            (e_top[2], true, None),
            (e_top[3], true, None),
        ],
        &[],
    )?;

    let ks = KernelSolid::new(model, solid_id)?;
    ks.validate()?;
    let hist = build_generated_history(&ks)?;
    Ok((ks, hist))
}

fn build_generated_history(solid: &KernelSolid) -> Result<EvolutionHistory, FeatureError> {
    let mut hist = EvolutionHistory::new();
    for fid in solid.face_ids() {
        let sig = FaceSignature::from_model(&solid.model, fid)?;
        hist.push_face(FaceEvolution {
            source: TopoTag::from_face(0, fid),
            kind: EvolutionKind::Generated,
            results: vec![fid],
            signature: Some(sig.clone()),
        });
        hist.record_face_signature(fid, sig);
    }
    for eid in solid.edge_ids() {
        let sig = EdgeSignature::from_model(&solid.model, 0, eid)?;
        hist.push_edge(EdgeEvolution {
            source: TopoTag::from_edge(0, eid),
            kind: EvolutionKind::Generated,
            results: vec![eid],
            signature: Some(sig.clone()),
        });
        hist.record_edge_signature(eid, sig);
    }
    for vid in solid.vertex_ids() {
        let sig = VertexSignature::from_model(&solid.model, 0, vid)?;
        hist.push_vertex(VertexEvolution {
            source: TopoTag::from_vertex(0, vid),
            kind: EvolutionKind::Generated,
            results: vec![vid],
            signature: Some(sig.clone()),
        });
        hist.record_vertex_signature(vid, sig);
    }
    Ok(hist)
}
