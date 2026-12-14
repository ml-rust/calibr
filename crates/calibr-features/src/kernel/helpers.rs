//! History propagation, curve construction, mass combination, and 3D vector math helpers.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::TAU;

use cadr::brep::{
    BrepError, Edge, EdgeId, EdgeSignature, EndCondition, EntityKind, EvolutionHistory,
    EvolutionKind, FaceEvolution, FaceId, FaceSignature, LocalRole, MassProperties, OriginFeature,
    PersistentRef, RadiusLaw, Surface, SurfaceKind, TopoTag, VertexSignature,
    combine_mass_properties,
};
use cadr::nurbs::NurbsCurve;

use crate::error::FeatureError;
use crate::spec::{FilletRadiusLaw, NurbsLoftEndCondition, NurbsSectionSpec};

use super::solid::{AXIS_DEGEN_TOL, KernelSolid, PlaneFaceEntry};
use super::transform::collect_adjacency;

pub(super) fn find_non_parallel_plane_pair(
    planes: &[PlaneFaceEntry],
) -> Option<(PlaneFaceEntry, PlaneFaceEntry)> {
    for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            if norm3(cross3(planes[i].2, planes[j].2)) > 1e-4 {
                return Some((planes[i], planes[j]));
            }
        }
    }
    None
}

pub(super) fn solve_3x3_planes(
    n1: [f64; 3],
    d1: f64,
    n2: [f64; 3],
    d2: f64,
    n3: [f64; 3],
    d3: f64,
) -> Option<[f64; 3]> {
    let c23 = cross3(n2, n3);
    let det = dot3(n1, c23);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    let c31 = cross3(n3, n1);
    let c12 = cross3(n1, n2);
    let inv = 1.0 / det;
    Some([
        (d1 * c23[0] + d2 * c31[0] + d3 * c12[0]) * inv,
        (d1 * c23[1] + d2 * c31[1] + d3 * c12[1]) * inv,
        (d1 * c23[2] + d2 * c31[2] + d3 * c12[2]) * inv,
    ])
}

pub(super) fn orthonormal_basis_from_normal(
    n: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    let ref_vec = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(ref_vec, n), "orthonormal basis u")?;
    let v = normalize3(cross3(n, u), "orthonormal basis v")?;
    Ok((u, v))
}

#[inline]
pub(super) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(super) fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

pub(super) fn to_cadr_radius_law(law: &FilletRadiusLaw) -> RadiusLaw {
    match law {
        FilletRadiusLaw::Constant(r) => RadiusLaw::Constant(*r),
        FilletRadiusLaw::Linear { start, end } => RadiusLaw::Linear {
            start: *start,
            end: *end,
        },
        FilletRadiusLaw::CubicHermite {
            start,
            end,
            start_slope,
            end_slope,
        } => RadiusLaw::CubicHermite {
            start: *start,
            end: *end,
            start_slope: *start_slope,
            end_slope: *end_slope,
        },
        FilletRadiusLaw::Samples(pts) => RadiusLaw::Samples(pts.clone()),
    }
}

pub(super) const fn to_cadr_end_condition(cond: NurbsLoftEndCondition) -> EndCondition {
    match cond {
        NurbsLoftEndCondition::Free => EndCondition::Free,
        NurbsLoftEndCondition::Tangent(d1) => EndCondition::Tangent(d1),
        NurbsLoftEndCondition::Curvature { d1, d2 } => EndCondition::Curvature { d1, d2 },
    }
}

pub(super) fn build_closed_nurbs_curve(
    spec: &NurbsSectionSpec,
) -> Result<NurbsCurve, FeatureError> {
    match spec {
        NurbsSectionSpec::Circle {
            center_mm,
            u_axis,
            v_axis,
            radius_mm,
        } => {
            check_finite3(*center_mm, "circle section center")?;
            if !radius_mm.is_finite() || *radius_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "circle section radius must be finite and positive, got {radius_mm}"
                )));
            }
            let u_hat = normalize3(*u_axis, "circle section u_axis")?;
            let v_raw = normalize3(*v_axis, "circle section v_axis")?;
            let uv_dot = dot3(u_hat, v_raw);
            let v_orth = [
                v_raw[0] - uv_dot * u_hat[0],
                v_raw[1] - uv_dot * u_hat[1],
                v_raw[2] - uv_dot * u_hat[2],
            ];
            let v_hat = normalize3(v_orth, "circle section v_axis orthogonal component")?;
            NurbsCurve::circle_arc(*center_mm, u_hat, v_hat, *radius_mm, 0.0, TAU)
                .map_err(|e| FeatureError::Kernel(BrepError::from(e)))
        }
        NurbsSectionSpec::Points { points_mm, degree } => {
            if points_mm.len() < 3 {
                return Err(FeatureError::InvalidParameter(format!(
                    "closed NURBS section requires at least 3 points, got {}",
                    points_mm.len()
                )));
            }
            for (idx, &p) in points_mm.iter().enumerate() {
                check_finite3(p, &format!("section point {idx}"))?;
            }
            let mut pts = points_mm.clone();
            if let (Some(&first), Some(&last)) = (pts.first(), pts.last())
                && norm3(sub3(last, first)) > 1e-7
            {
                pts.push(first);
            }
            let req_deg = if *degree == 0 { 3 } else { *degree };
            let deg = req_deg.min(pts.len().saturating_sub(1)).max(1);
            if deg >= 3
                && let Some(d1) = periodic_seam_tangent(&pts)
            {
                return NurbsCurve::interpolate_g2(&pts, Some(d1), Some(d1), None, None)
                    .map_err(|e| FeatureError::Kernel(BrepError::from(e)));
            }
            NurbsCurve::interpolate(&pts, deg).map_err(|e| FeatureError::Kernel(BrepError::from(e)))
        }
    }
}

fn periodic_seam_tangent(pts: &[[f64; 3]]) -> Option<[f64; 3]> {
    if pts.len() < 4 {
        return None;
    }
    let mut total = 0.0_f64;
    let mut first_seg = 0.0_f64;
    let mut last_seg = 0.0_f64;
    for (idx, pair) in pts.windows(2).enumerate() {
        let seg = norm3(sub3(pair[1], pair[0])).sqrt();
        if !seg.is_finite() || seg <= 0.0 {
            return None;
        }
        if idx == 0 {
            first_seg = seg;
        }
        last_seg = seg;
        total += seg;
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let du_next = first_seg / total;
    let du_prev = last_seg / total;
    let span = du_prev + du_next;
    if !du_next.is_finite()
        || !du_prev.is_finite()
        || du_next <= 1e-14
        || du_prev <= 1e-14
        || span <= 1e-14
    {
        return None;
    }
    let alpha = du_prev / (du_next * span);
    let beta = du_next / (du_prev * span);
    let d1 = add3(
        scale3(sub3(pts[1], pts[0]), alpha),
        scale3(sub3(pts[pts.len() - 1], pts[pts.len() - 2]), beta),
    );
    (d1.iter().all(|v| v.is_finite()) && norm3(d1) > 1e-12).then_some(d1)
}

pub(super) fn build_spine_nurbs_curve(
    spine_points: &[[f64; 3]],
    closed_spine: bool,
) -> Result<NurbsCurve, FeatureError> {
    let min_pts = if closed_spine { 3 } else { 2 };
    if spine_points.len() < min_pts {
        return Err(FeatureError::InvalidParameter(format!(
            "NURBS sweep spine requires at least {min_pts} points, got {}",
            spine_points.len()
        )));
    }
    for (idx, &p) in spine_points.iter().enumerate() {
        check_finite3(p, &format!("spine point {idx}"))?;
    }
    let mut pts = spine_points.to_vec();
    if closed_spine
        && let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && norm3(sub3(last, first)) > 1e-7
    {
        pts.push(first);
    }
    let deg = 3usize.min(pts.len().saturating_sub(1)).max(1);
    NurbsCurve::interpolate(&pts, deg).map_err(|e| FeatureError::Kernel(BrepError::from(e)))
}

/// Category of kernel operation used when synthesizing provenance roles for new entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryRoleKind {
    /// Solid Boolean union, difference, or intersection.
    Boolean,
    /// Edge fillet or chamfer blend operation.
    Blend,
    /// Non-destructive direct face edit (`OffsetFace`, `MoveFace`, `DeleteFace`).
    DirectEdit,
    /// Thin-wall solid shelling operation.
    Shell,
    /// Uniform solid face offset operation.
    Offset,
    /// Curved NURBS solid sweep operation.
    Sweep,
    /// Curved NURBS solid loft operation.
    Loft,
    /// Planar side-face draft operation.
    Draft,
    /// Structural rib or web operation.
    Rib,
    /// Helical thread sweep operation.
    Helix,
    /// Sheet-metal flange, hem, or jog operation.
    SheetMetal,
    /// Analytic or extruded geometric primitive operation.
    Primitive,
    /// Open surface creation, trimming, extension, or knitting operation.
    Surface,
}

/// Rewrites `hist` after a signed direct-edit Boolean so `target_face_id` (`source = 0`)
/// maps via `EvolutionKind::Modified` to the surviving offset cap faces from `delta_cap_fid`
/// (`source = 1`), preserving downstream PTN continuity when the face survives.
pub fn retarget_direct_edit_history(
    hist: &mut EvolutionHistory,
    out_solid: &KernelSolid,
    target_face_id: FaceId,
    delta_cap_fid: FaceId,
) {
    let target_tag = TopoTag::from_face(0, target_face_id);
    let delta_tag = TopoTag::from_face(1, delta_cap_fid);
    let live_faces: BTreeSet<FaceId> = out_solid.face_ids().into_iter().collect();

    let mut moved_fids: Vec<FaceId> = hist
        .faces
        .iter()
        .filter(|fe| fe.source == delta_tag && fe.kind != EvolutionKind::Deleted)
        .flat_map(|fe| fe.results.iter().copied())
        .filter(|fid| live_faces.contains(fid))
        .collect();
    moved_fids.sort();
    moved_fids.dedup();

    if moved_fids.is_empty() {
        return;
    }

    let mut updated_target = false;
    for fe in &mut hist.faces {
        if fe.source == target_tag {
            fe.kind = EvolutionKind::Modified;
            fe.results = moved_fids.clone();
            updated_target = true;
        } else if fe.source == delta_tag {
            fe.kind = EvolutionKind::Deleted;
            fe.results.clear();
        }
    }
    if !updated_target {
        hist.push_face(FaceEvolution {
            source: target_tag,
            kind: EvolutionKind::Modified,
            results: moved_fids,
            signature: None,
        });
    }
}

/// Propagates upstream [`PersistentRef`] provenance, avoids `Generated`/`Modified` `TopoTag`
/// collisions, assigns deterministic semantic roles to new entities, and populates signatures
/// and adjacencies on `hist` for `out_solid`.
pub fn enrich_step_history(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    out_solid: &KernelSolid,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    guard_generated_tag_collisions(hist);
    propagate_face_refs(prev_a, prev_b, origin, hist)?;
    propagate_edge_refs(prev_a, prev_b, origin, hist)?;
    assign_generated_entities_and_signatures(out_solid, origin, role_kind, hist)
}

fn propagate_face_refs(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    origin: OriginFeature,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let prev_a_faces = collect_prev_face_refs(0, prev_a);
    let prev_b_faces = collect_prev_face_refs(1, prev_b);

    let face_updates: Vec<(TopoTag, Option<PersistentRef>, Vec<FaceId>)> = hist
        .faces
        .iter()
        .map(|fe| {
            let pref = hist
                .face_source_ref(fe.source)
                .or_else(|| prev_a_faces.get(&fe.source).copied())
                .or_else(|| prev_b_faces.get(&fe.source).copied());
            let res = if fe.kind == EvolutionKind::Deleted {
                Vec::new()
            } else {
                fe.results.clone()
            };
            (fe.source, pref, res)
        })
        .collect();

    for (tag, pref_opt, results) in face_updates {
        if let Some(pref) = pref_opt {
            if hist.face_source_ref(tag).is_none() {
                hist.record_face_source_ref(tag, pref);
            }
            if let [single] = results.as_slice() {
                if hist.face_result_ref(*single).is_none() {
                    hist.record_face_result_ref(*single, pref);
                }
            } else {
                for (s_idx, &res_fid) in results.iter().enumerate() {
                    if hist.face_result_ref(res_fid).is_none() {
                        let s_u32 = u32::try_from(s_idx).map_err(|_| {
                            FeatureError::InvalidParameter(
                                "face split index overflows u32".to_string(),
                            )
                        })?;
                        hist.record_face_result_ref(res_fid, pref.derive_split(origin, s_u32));
                    }
                }
            }
        }
    }
    Ok(())
}

fn propagate_edge_refs(
    prev_a: Option<(&KernelSolid, &[EvolutionHistory])>,
    prev_b: Option<(&KernelSolid, &[EvolutionHistory])>,
    origin: OriginFeature,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let prev_a_edges = collect_prev_edge_refs(0, prev_a);
    let prev_b_edges = collect_prev_edge_refs(1, prev_b);

    let edge_updates: Vec<(TopoTag, Option<PersistentRef>, Vec<EdgeId>)> = hist
        .edges
        .iter()
        .map(|ee| {
            let pref = hist
                .edge_source_ref(ee.source)
                .or_else(|| prev_a_edges.get(&ee.source).copied())
                .or_else(|| prev_b_edges.get(&ee.source).copied());
            let res = if ee.kind == EvolutionKind::Deleted {
                Vec::new()
            } else {
                ee.results.clone()
            };
            (ee.source, pref, res)
        })
        .collect();

    for (tag, pref_opt, results) in edge_updates {
        if let Some(pref) = pref_opt {
            if hist.edge_source_ref(tag).is_none() {
                hist.record_edge_source_ref(tag, pref);
            }
            if let [single] = results.as_slice() {
                if hist.edge_result_ref(*single).is_none() {
                    hist.record_edge_result_ref(*single, pref);
                }
            } else {
                for (s_idx, &res_eid) in results.iter().enumerate() {
                    if hist.edge_result_ref(res_eid).is_none() {
                        let s_u32 = u32::try_from(s_idx).map_err(|_| {
                            FeatureError::InvalidParameter(
                                "edge split index overflows u32".to_string(),
                            )
                        })?;
                        hist.record_edge_result_ref(res_eid, pref.derive_split(origin, s_u32));
                    }
                }
            }
        }
    }
    Ok(())
}

fn assign_generated_entities_and_signatures(
    out_solid: &KernelSolid,
    origin: OriginFeature,
    role_kind: HistoryRoleKind,
    hist: &mut EvolutionHistory,
) -> Result<(), FeatureError> {
    let adj = collect_adjacency(out_solid)?;

    let mut unmapped_faces: Vec<(FaceId, FaceSignature)> = Vec::new();
    for fid in out_solid.face_ids() {
        let sig = FaceSignature::from_model(&out_solid.model, fid)?;
        if hist.face_result_ref(fid).is_none() {
            unmapped_faces.push((fid, sig.clone()));
        }
        hist.record_face_signature(fid, sig);
    }
    unmapped_faces.sort_by(|a, b| a.1.cmp_deterministic(&b.1).then_with(|| a.0.cmp(&b.0)));

    for (idx, (fid, _)) in unmapped_faces.into_iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("generated face count overflows u32".to_string())
        })?;
        let role = generated_role(role_kind, 0, idx_u32);
        let pref = PersistentRef::root(origin, EntityKind::Face, role);
        hist.record_face_result_ref(fid, pref);
    }

    let mut face_refs: BTreeMap<FaceId, PersistentRef> = BTreeMap::new();
    for fid in out_solid.face_ids() {
        if let Some(pref) = hist.face_result_ref(fid) {
            face_refs.insert(fid, pref);
        }
    }
    for (&fid, nbs) in &adj.face_adj {
        let adj_refs: BTreeSet<PersistentRef> = nbs
            .iter()
            .filter_map(|nb| face_refs.get(nb).copied())
            .collect();
        if !adj_refs.is_empty() {
            hist.record_face_adjacency(fid, adj_refs);
        }
    }

    let mut unmapped_edges: Vec<(EdgeId, EdgeSignature)> = Vec::new();
    for eid in out_solid.edge_ids() {
        let mut sig = EdgeSignature::from_model(&out_solid.model, 0, eid)?;
        let adj_refs: BTreeSet<PersistentRef> = adj
            .edge_faces
            .get(&eid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| face_refs.get(fid).copied())
            .collect();
        sig.adjacent_face_refs = adj_refs.clone();
        sig.canonicalize();
        if hist.edge_result_ref(eid).is_none() {
            unmapped_edges.push((eid, sig.clone()));
        }
        hist.record_edge_signature(eid, sig);
        if !adj_refs.is_empty() {
            hist.record_edge_adjacency(eid, adj_refs);
        }
    }
    unmapped_edges.sort_by(|a, b| a.1.cmp_deterministic(&b.1).then_with(|| a.0.cmp(&b.0)));

    for (idx, (eid, _)) in unmapped_edges.into_iter().enumerate() {
        let idx_u32 = u32::try_from(idx).map_err(|_| {
            FeatureError::InvalidParameter("generated edge count overflows u32".to_string())
        })?;
        let role = generated_role(role_kind, 1, idx_u32);
        hist.record_edge_result_ref(eid, PersistentRef::root(origin, EntityKind::Edge, role));
    }

    let mut edge_refs: BTreeMap<EdgeId, PersistentRef> = BTreeMap::new();
    for eid in out_solid.edge_ids() {
        if let Some(pref) = hist.edge_result_ref(eid) {
            edge_refs.insert(eid, pref);
        }
    }
    for vid in out_solid.vertex_ids() {
        let mut sig = VertexSignature::from_model(&out_solid.model, 0, vid)?;
        let inc_e: BTreeSet<PersistentRef> = adj
            .vertex_edges
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|eid| edge_refs.get(eid).copied())
            .collect();
        let inc_f: BTreeSet<PersistentRef> = adj
            .vertex_faces
            .get(&vid)
            .into_iter()
            .flat_map(|s| s.iter())
            .filter_map(|fid| face_refs.get(fid).copied())
            .collect();
        sig.incident_edge_refs = inc_e.clone();
        sig.incident_face_refs = inc_f.clone();
        hist.record_vertex_signature(vid, sig);
        let adj_refs: BTreeSet<PersistentRef> = inc_e.into_iter().chain(inc_f).collect();
        if !adj_refs.is_empty() {
            hist.record_vertex_adjacency(vid, adj_refs);
        }
    }

    Ok(())
}

const fn generated_role(role_kind: HistoryRoleKind, b_slot: u32, index: u32) -> LocalRole {
    match role_kind {
        HistoryRoleKind::Blend => LocalRole::Blend { index },
        HistoryRoleKind::Boolean => LocalRole::Intersection {
            a_slot: 0,
            b_slot,
            branch: index,
        },
        HistoryRoleKind::DirectEdit
        | HistoryRoleKind::Shell
        | HistoryRoleKind::Offset
        | HistoryRoleKind::Draft
        | HistoryRoleKind::SheetMetal
        | HistoryRoleKind::Primitive => LocalRole::Body { index },
        HistoryRoleKind::Sweep
        | HistoryRoleKind::Loft
        | HistoryRoleKind::Rib
        | HistoryRoleKind::Helix
        | HistoryRoleKind::Surface => LocalRole::Side { index },
    }
}

fn guard_generated_tag_collisions(hist: &mut EvolutionHistory) {
    let non_gen_face_tags: BTreeSet<TopoTag> = hist
        .faces
        .iter()
        .filter(|fe| fe.kind != EvolutionKind::Generated)
        .map(|fe| fe.source)
        .collect();
    for fe in &mut hist.faces {
        if fe.kind == EvolutionKind::Generated && non_gen_face_tags.contains(&fe.source) {
            fe.source.source = fe.source.source.saturating_add(10);
        }
    }

    let non_gen_edge_tags: BTreeSet<TopoTag> = hist
        .edges
        .iter()
        .filter(|ee| ee.kind != EvolutionKind::Generated)
        .map(|ee| ee.source)
        .collect();
    for ee in &mut hist.edges {
        if ee.kind == EvolutionKind::Generated && non_gen_edge_tags.contains(&ee.source) {
            ee.source.source = ee.source.source.saturating_add(10);
        }
    }
}

fn collect_prev_face_refs(
    source_slot: u32,
    prev: Option<(&KernelSolid, &[EvolutionHistory])>,
) -> BTreeMap<TopoTag, PersistentRef> {
    let Some((solid, history)) = prev else {
        return BTreeMap::new();
    };
    let Some(last) = history.last() else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for fid in solid.face_ids() {
        if let Some(pref) = last.face_result_ref(fid) {
            out.insert(TopoTag::from_face(source_slot, fid), pref);
        }
    }
    out
}

fn collect_prev_edge_refs(
    source_slot: u32,
    prev: Option<(&KernelSolid, &[EvolutionHistory])>,
) -> BTreeMap<TopoTag, PersistentRef> {
    let Some((solid, history)) = prev else {
        return BTreeMap::new();
    };
    let Some(last) = history.last() else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for eid in solid.edge_ids() {
        if let Some(pref) = last.edge_result_ref(eid) {
            out.insert(TopoTag::from_edge(source_slot, eid), pref);
        }
    }
    out
}

/// Combines mass properties across disjoint solid bodies via exact parallel-axis shifts.
pub fn kernel_combine_mass(parts: &[MassProperties]) -> Result<MassProperties, FeatureError> {
    if parts.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "cannot combine an empty slice of MassProperties".to_string(),
        ));
    }
    Ok(combine_mass_properties(parts)?)
}

pub(super) fn slice_nurbs3_for_edge(
    nc: &NurbsCurve,
    t_range: (f64, f64),
) -> Result<NurbsCurve, FeatureError> {
    let (d0, _d1) = nc.domain();
    let mut cur = nc.clone();
    if t_range.0 > d0 + 1e-11 {
        let (_, right) = cur.split(t_range.0).map_err(BrepError::from)?;
        cur = right;
    }
    let (_, cur_d1) = cur.domain();
    if t_range.1 < cur_d1 - 1e-11 {
        let (left, _) = cur.split(t_range.1).map_err(BrepError::from)?;
        cur = left;
    }
    Ok(cur)
}

#[inline]
pub(super) fn clamp_surface_uv(surface: &Surface, u: f64, v: f64) -> (f64, f64) {
    match surface {
        Surface::Nurbs(ns) => {
            let (u_min, u_max) = ns.domain_u();
            let (v_min, v_max) = ns.domain_v();
            let uc = if u >= u_min - 1e-10 && u <= u_max + 1e-10 {
                u.clamp(u_min, u_max)
            } else {
                u
            };
            let vc = if v >= v_min - 1e-10 && v <= v_max + 1e-10 {
                v.clamp(v_min, v_max)
            } else {
                v
            };
            (uc, vc)
        }
        _ => (u, v),
    }
}

#[inline]
pub(super) fn project_uv(
    p: [f64; 3],
    origin: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
) -> [f64; 2] {
    let rel = sub3(p, origin);
    [dot3(rel, u_axis), dot3(rel, v_axis)]
}

#[inline]
pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) fn neg3(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

pub(super) fn check_finite3(v: [f64; 3], label: &str) -> Result<(), FeatureError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(FeatureError::InvalidParameter(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

pub(super) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], FeatureError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len <= AXIS_DEGEN_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "{label} has zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

#[inline]
fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(super) fn canonical_vec3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_f64(v[0]),
        canonical_f64(v[1]),
        canonical_f64(v[2]),
    ]
}

pub(super) fn cmp_vec3(a: &[f64; 3], b: &[f64; 3]) -> std::cmp::Ordering {
    canonical_f64(a[0])
        .total_cmp(&canonical_f64(b[0]))
        .then_with(|| canonical_f64(a[1]).total_cmp(&canonical_f64(b[1])))
        .then_with(|| canonical_f64(a[2]).total_cmp(&canonical_f64(b[2])))
}

pub(super) const fn surface_kind_tag(kind: SurfaceKind) -> u8 {
    match kind {
        SurfaceKind::Plane => 0,
        SurfaceKind::Cylinder => 1,
        SurfaceKind::Cone => 2,
        SurfaceKind::Sphere => 3,
        SurfaceKind::Torus => 4,
        SurfaceKind::Nurbs => 5,
    }
}

fn hash_f64(hasher: &mut blake3::Hasher, x: f64) {
    hasher.update(&canonical_f64(x).to_bits().to_le_bytes());
}

pub(super) fn hash_vec3(hasher: &mut blake3::Hasher, v: [f64; 3]) {
    hash_f64(hasher, v[0]);
    hash_f64(hasher, v[1]);
    hash_f64(hasher, v[2]);
}

pub(crate) fn hash_mass_properties(hasher: &mut blake3::Hasher, mass: &MassProperties) {
    hash_f64(hasher, mass.volume);
    hash_f64(hasher, mass.surface_area);
    hash_f64(hasher, mass.mass);
    hash_f64(hasher, mass.density);
    hash_vec3(hasher, mass.centroid);
    for row in &mass.inertia_centroid {
        hash_vec3(hasher, *row);
    }
    hash_vec3(hasher, mass.principal_moments);
    hash_vec3(hasher, mass.bounding_box.0);
    hash_vec3(hasher, mass.bounding_box.1);
}

/// Propagates from `seed_edges` along tangent-continuous (G1) B-Rep edges of `solid` whose
/// unit tangent vectors agree within `angle_tol_deg` degrees at shared vertices.
///
/// Returns the discovered edge chain in deterministic BFS order without duplicates.
pub fn propagate_tangent_chain(
    solid: &KernelSolid,
    seed_edges: &[EdgeId],
    angle_tol_deg: f64,
) -> Vec<EdgeId> {
    if seed_edges.is_empty() || !angle_tol_deg.is_finite() {
        return Vec::new();
    }
    let Ok(adj) = collect_adjacency(solid) else {
        return Vec::new();
    };
    let cos_tol = angle_tol_deg.clamp(0.0, 180.0).to_radians().cos();

    let mut visited: BTreeSet<EdgeId> = BTreeSet::new();
    let mut queue: VecDeque<EdgeId> = VecDeque::new();
    let mut result: Vec<EdgeId> = Vec::new();

    for &eid in seed_edges {
        if solid.model.edges.contains(eid) && visited.insert(eid) {
            queue.push_back(eid);
            result.push(eid);
        }
    }

    while let Some(cur_eid) = queue.pop_front() {
        let Some(cur_edge) = solid.model.edges.get(cur_eid) else {
            continue;
        };
        if cur_edge.start == cur_edge.end {
            continue;
        }
        for &(vid, is_end) in &[(cur_edge.start, false), (cur_edge.end, true)] {
            let Some(t_in) = edge_incoming_tangent_at(cur_edge, is_end) else {
                continue;
            };
            let Some(inc_edges) = adj.vertex_edges.get(&vid) else {
                continue;
            };
            let mut best_next: Option<(f64, EdgeId)> = None;
            for &cand_eid in inc_edges {
                if cand_eid == cur_eid || visited.contains(&cand_eid) {
                    continue;
                }
                let Some(cand_edge) = solid.model.edges.get(cand_eid) else {
                    continue;
                };
                if cand_edge.start == cand_edge.end {
                    continue;
                }
                let cand_is_start = cand_edge.start == vid;
                if !cand_is_start && cand_edge.end != vid {
                    continue;
                }
                let Some(t_out) = edge_outgoing_tangent_at(cand_edge, cand_is_start) else {
                    continue;
                };
                let alignment = dot3(t_in, t_out);
                if alignment >= cos_tol
                    && best_next.is_none_or(|(best_align, _)| alignment > best_align)
                {
                    best_next = Some((alignment, cand_eid));
                }
            }
            if let Some((_, next_eid)) = best_next
                && visited.insert(next_eid)
            {
                queue.push_back(next_eid);
                result.push(next_eid);
            }
        }
    }

    result
}

fn edge_incoming_tangent_at(edge: &Edge, at_end: bool) -> Option<[f64; 3]> {
    let t = if at_end {
        edge.t_range.1
    } else {
        edge.t_range.0
    };
    let raw = edge.curve.tangent(t).ok()?;
    let unit = normalize3(raw, "edge tangent").ok()?;
    if at_end {
        Some(unit)
    } else {
        Some([-unit[0], -unit[1], -unit[2]])
    }
}

fn edge_outgoing_tangent_at(edge: &Edge, at_start: bool) -> Option<[f64; 3]> {
    let t = if at_start {
        edge.t_range.0
    } else {
        edge.t_range.1
    };
    let raw = edge.curve.tangent(t).ok()?;
    let unit = normalize3(raw, "edge tangent").ok()?;
    if at_start {
        Some(unit)
    } else {
        Some([-unit[0], -unit[1], -unit[2]])
    }
}
