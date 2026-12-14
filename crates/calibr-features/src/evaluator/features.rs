//! Group, align, extrude, revolve, boolean, and generative target evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use cadr::brep::{
    BooleanOp, BrepError, EvolutionHistory, ExtrudeConfig, FaceId, OriginFeature, Profile2d,
    ProfileLoop2d, ProfileSegment2d, RevolveConfig, TessellationLod, TriangleBvh,
};
use cadr::nurbs::NurbsCurve2d;
use calibr_model::{BodyId, FeatureId};
use calibr_sketch::{Sketch2d, SketchSegmentKind};

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, KernelTransform, bboxes_overlap, enrich_step_history,
    kernel_boolean, kernel_boolean_multi, kernel_extrude, kernel_extrude_drafted, kernel_revolve,
    kernel_sew_flush_solids, make_thin_wall_profile, shift_profile_along_normal, transform_solid,
};
use crate::spec::{
    AlignMode, AlignSpec, BodyRole, BooleanKind, BooleanOpSpec, DropToWorkplaneSpec,
    ExtrudeEndCondition, ExtrudeOp, FaceSelector, FeatureTargetBody, GroupSpec, HoleKindSpec,
    HoleOp, ProfileSource, RevolveOp, VertexSelector,
};

use super::patterns::{resolve_face_selector, resolve_profile};
use super::types::{EvalOutput, LiveBodySlot, UpdatedBody, WaveEvalCtx};

pub(super) fn eval_group_feature(
    fid: FeatureId,
    g: &GroupSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if g.target_bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "group feature {fid} requires at least one target body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered_ids = Vec::with_capacity(g.target_bodies.len());
    for &bid in &g.target_bodies {
        if seen.insert(bid) {
            ordered_ids.push(bid);
        }
    }

    let mut solid_slots: Vec<(BodyId, &LiveBodySlot)> = Vec::new();
    let mut hole_slots: Vec<(BodyId, &LiveBodySlot)> = Vec::new();
    for &bid in &ordered_ids {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        match slot.role {
            BodyRole::Solid => solid_slots.push((bid, slot)),
            BodyRole::Hole => hole_slots.push((bid, slot)),
            BodyRole::Surface => {
                return Err(FeatureError::InvalidParameter(format!(
                    "group feature {fid} cannot include open surface body {bid}"
                )));
            }
        }
    }
    if solid_slots.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "group feature {fid} requires at least one Solid body"
        )));
    }

    const GROUP_BBOX_PAD: f64 = 1e-4;
    struct GroupCluster {
        body_id: BodyId,
        solid: KernelSolid,
        bbox: ([f64; 3], [f64; 3]),
        history: Vec<EvolutionHistory>,
    }

    let mut clusters: Vec<GroupCluster> = Vec::with_capacity(solid_slots.len());
    let mut emitted_histories = Vec::new();
    let mut step_counter = origin.step;

    for &(bid, s_slot) in &solid_slots {
        let mut cur_id = bid;
        let mut cur_solid = s_slot.solid.clone();
        let mut cur_bbox = cur_solid.bounding_box()?;
        let mut cur_history = s_slot.history.clone();
        let mut merged_into_primary = false;

        let mut next_clusters: Vec<GroupCluster> = Vec::with_capacity(clusters.len() + 1);
        for (c_idx, cl) in clusters.into_iter().enumerate() {
            if !bboxes_overlap(cl.bbox, cur_bbox, GROUP_BBOX_PAD) {
                next_clusters.push(cl);
                continue;
            }

            let is_primary_target = !merged_into_primary && (c_idx == 0 || cl.body_id == g.body);
            let (op_a, hist_a, op_b, hist_b) = if merged_into_primary {
                (&cur_solid, &cur_history, &cl.solid, &cl.history)
            } else {
                (&cl.solid, &cl.history, &cur_solid, &cur_history)
            };

            let (mut out_solids, mut hist) = kernel_boolean_multi(op_a, op_b, BooleanOp::Union)?;
            if out_solids.len() == 1 {
                let merged_solid = out_solids.pop().ok_or_else(|| {
                    FeatureError::NonManifold("expected single union solid".to_string())
                })?;
                let step_origin = OriginFeature::new(origin.feature_id, step_counter);
                step_counter = step_counter.saturating_add(1);
                enrich_step_history(
                    Some((op_a, hist_a.as_slice())),
                    Some((op_b, hist_b.as_slice())),
                    &merged_solid,
                    step_origin,
                    HistoryRoleKind::Boolean,
                    &mut hist,
                )?;
                let mut combined_hist = hist_a.clone();
                combined_hist.push(hist.clone());
                emitted_histories.push(hist);

                if cl.body_id == g.body || (!merged_into_primary && cur_id != g.body) {
                    cur_id = cl.body_id;
                }
                if is_primary_target {
                    merged_into_primary = true;
                }
                cur_solid = merged_solid;
                cur_bbox = cur_solid.bounding_box()?;
                cur_history = combined_hist;
            } else {
                next_clusters.push(cl);
            }
        }

        let cluster = GroupCluster {
            body_id: cur_id,
            solid: cur_solid,
            bbox: cur_bbox,
            history: cur_history,
        };
        if merged_into_primary {
            next_clusters.insert(0, cluster);
        } else {
            next_clusters.push(cluster);
        }
        clusters = next_clusters;
    }

    for &(_, h_slot) in &hole_slots {
        let h_bbox = h_slot.solid.bounding_box()?;
        for cl in &mut clusters {
            if !bboxes_overlap(cl.bbox, h_bbox, GROUP_BBOX_PAD) {
                continue;
            }
            let (next_solid, mut hist) =
                kernel_boolean(&cl.solid, &h_slot.solid, BooleanOp::Difference)?;
            let step_origin = OriginFeature::new(origin.feature_id, step_counter);
            step_counter = step_counter.saturating_add(1);
            enrich_step_history(
                Some((&cl.solid, &cl.history)),
                Some((&h_slot.solid, &h_slot.history)),
                &next_solid,
                step_origin,
                HistoryRoleKind::Boolean,
                &mut hist,
            )?;
            cl.history.push(hist.clone());
            emitted_histories.push(hist);
            cl.solid = next_solid;
            cl.bbox = cl.solid.bounding_box()?;
        }
    }

    let primary_idx = clusters
        .iter()
        .position(|cl| cl.body_id == g.body)
        .unwrap_or(0);
    let group_name = (!g.name.trim().is_empty()).then(|| g.name.clone());
    let mut updated_bodies = Vec::with_capacity(clusters.len());
    let mut kept_ids = BTreeSet::new();
    for (idx, cl) in clusters.into_iter().enumerate() {
        let (id, name) = if idx == primary_idx {
            (g.body, group_name.clone())
        } else {
            (cl.body_id, None)
        };
        kept_ids.insert(id);
        updated_bodies.push(UpdatedBody {
            id,
            name,
            role: Some(BodyRole::Solid),
            solid: cl.solid,
            history: cl.history,
        });
    }

    let removed_bodies: Vec<BodyId> = ordered_ids
        .into_iter()
        .filter(|bid| !kept_ids.contains(bid))
        .collect();

    Ok(EvalOutput {
        updated_bodies,
        removed_bodies,
        emitted_histories,
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_align_feature(
    fid: FeatureId,
    a: &AlignSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if a.bodies.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "align feature {fid} requires at least one body"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut ordered_ids = Vec::with_capacity(a.bodies.len());
    for &bid in &a.bodies {
        if seen.insert(bid) {
            ordered_ids.push(bid);
        }
    }

    let mut bboxes: Vec<(BodyId, [f64; 3], [f64; 3])> = Vec::with_capacity(ordered_ids.len());
    let mut group_min = [f64::INFINITY; 3];
    let mut group_max = [f64::NEG_INFINITY; 3];
    for &bid in &ordered_ids {
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        let (bmin, bmax) = slot.solid.bounding_box()?;
        for k in 0..3 {
            group_min[k] = group_min[k].min(bmin[k]);
            group_max[k] = group_max[k].max(bmax[k]);
        }
        bboxes.push((bid, bmin, bmax));
    }

    let group_center = [
        0.5 * (group_min[0] + group_max[0]),
        0.5 * (group_min[1] + group_max[1]),
        0.5 * (group_min[2] + group_max[2]),
    ];
    let modes = [a.axis_x, a.axis_y, a.axis_z];

    let mut updated_bodies = Vec::new();
    let mut emitted_histories = Vec::new();
    for (idx, (bid, bmin, bmax)) in bboxes.into_iter().enumerate() {
        let mut delta = [0.0; 3];
        for k in 0..3 {
            if let Some(mode) = modes[k] {
                delta[k] = match mode {
                    AlignMode::Min => group_min[k] - bmin[k],
                    AlignMode::Center => group_center[k] - 0.5 * (bmin[k] + bmax[k]),
                    AlignMode::Max => group_max[k] - bmax[k],
                };
            }
        }
        if delta[0].abs() <= 1e-12 && delta[1].abs() <= 1e-12 && delta[2].abs() <= 1e-12 {
            continue;
        }
        let slot = slots.get(&bid).ok_or(FeatureError::MissingBody(bid))?;
        let step_origin =
            OriginFeature::new(origin.feature_id, origin.step.saturating_add(idx as u32));
        let (out_solid, hist) = transform_solid(
            &slot.solid,
            &KernelTransform::translation(delta),
            step_origin,
        )?;
        let mut next_hist = slot.history.clone();
        next_hist.push(hist.clone());
        updated_bodies.push(UpdatedBody {
            id: bid,
            name: None,
            role: None,
            solid: out_solid,
            history: next_hist,
        });
        emitted_histories.push(hist);
    }

    Ok(EvalOutput {
        updated_bodies,
        emitted_histories,
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn eval_drop_to_workplane_feature(
    fid: FeatureId,
    d: &DropToWorkplaneSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if !d.plane_z.is_finite() {
        return Err(FeatureError::InvalidParameter(format!(
            "drop_to_workplane feature {fid} plane_z must be finite, got {}",
            d.plane_z
        )));
    }
    let slot = slots
        .get(&d.body)
        .ok_or(FeatureError::MissingBody(d.body))?;
    let (bmin, _) = slot.solid.bounding_box()?;
    let dz = d.plane_z - bmin[2];
    if dz.abs() <= 1e-12 {
        return Ok(EvalOutput::empty(fid));
    }
    let (out_solid, hist) = transform_solid(
        &slot.solid,
        &KernelTransform::translation([0.0, 0.0, dz]),
        origin,
    )?;
    let mut next_hist = slot.history.clone();
    next_hist.push(hist.clone());
    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: d.body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_hist,
        }],
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}

pub(super) fn extrude_target_body_id(target: FeatureTargetBody) -> BodyId {
    match target {
        FeatureTargetBody::MergeInto(bid)
        | FeatureTargetBody::NewBody(bid)
        | FeatureTargetBody::Auto(bid) => bid,
    }
}

fn profile_centroid_3d(profile: &Profile2d) -> [f64; 3] {
    let pts = &profile.outer.segments;
    if pts.is_empty() {
        return profile.plane_origin;
    }
    let mut su = 0.0_f64;
    let mut sv = 0.0_f64;
    let mut count = 0usize;
    for seg in pts {
        if let Ok(p) = seg.start_point() {
            su += p[0];
            sv += p[1];
            count += 1;
        }
    }
    if count == 0 {
        return profile.plane_origin;
    }
    let n = count as f64;
    let cu = su / n;
    let cv = sv / n;
    [
        profile.plane_origin[0] + cu * profile.u_axis[0] + cv * profile.v_axis[0],
        profile.plane_origin[1] + cu * profile.u_axis[1] + cv * profile.v_axis[1],
        profile.plane_origin[2] + cu * profile.u_axis[2] + cv * profile.v_axis[2],
    ]
}

fn resolve_vertex_selector(
    solid: &KernelSolid,
    history: &[EvolutionHistory],
    selector: &VertexSelector,
    fid: FeatureId,
) -> Result<[f64; 3], FeatureError> {
    let vid = match selector {
        VertexSelector::Anchor(anchor) => solid.resolve_vertex_anchor(history, anchor, fid)?,
        VertexSelector::NearPoint {
            point_mm,
            tolerance_mm,
        } => solid.matching_vertex_near(*point_mm, *tolerance_mm)?,
    };
    let v = solid
        .model
        .vertices
        .get(vid)
        .ok_or_else(|| FeatureError::InvalidParameter(format!("missing vertex {vid:?}")))?;
    Ok(v.point)
}

fn discretize_profile_loop_2d(lp: &ProfileLoop2d) -> Result<Vec<[f64; 2]>, FeatureError> {
    let mut pts = Vec::new();
    for seg in &lp.segments {
        match seg {
            ProfileSegment2d::Line { start, .. } => pts.push(*start),
            ProfileSegment2d::Arc { .. } | ProfileSegment2d::Nurbs(_) => {
                let (t0, t1) = seg.domain();
                for k in 0..8 {
                    let t = t0 + (t1 - t0) * (k as f64 / 8.0);
                    pts.push(seg.eval(t)?);
                }
            }
            ProfileSegment2d::Circle { .. } => {
                let (t0, t1) = seg.domain();
                for k in 0..16 {
                    let t = t0 + (t1 - t0) * (k as f64 / 16.0);
                    pts.push(seg.eval(t)?);
                }
            }
        }
    }
    Ok(pts)
}

fn point_in_polygon_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let crosses_y = (pi[1] > pt[1]) != (pj[1] > pt[1]);
        if crosses_y {
            let x_int = pj[0] + (pt[1] - pj[1]) * (pi[0] - pj[0]) / (pi[1] - pj[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn sample_profile_interior_points_3d(profile: &Profile2d) -> Result<Vec<[f64; 3]>, FeatureError> {
    let outer_poly = discretize_profile_loop_2d(&profile.outer)?;
    if outer_poly.is_empty() {
        return Ok(vec![profile.plane_origin]);
    }
    let mut hole_polys = Vec::with_capacity(profile.holes.len());
    for hole in &profile.holes {
        hole_polys.push(discretize_profile_loop_2d(hole)?);
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut su = 0.0;
    let mut sv = 0.0;
    for &p in &outer_poly {
        u_min = u_min.min(p[0]);
        u_max = u_max.max(p[0]);
        v_min = v_min.min(p[1]);
        v_max = v_max.max(p[1]);
        su += p[0];
        sv += p[1];
    }
    let centroid = [
        su / (outer_poly.len() as f64),
        sv / (outer_poly.len() as f64),
    ];
    let is_inside = |pt: [f64; 2]| -> bool {
        point_in_polygon_2d(pt, &outer_poly)
            && !hole_polys.iter().any(|hp| point_in_polygon_2d(pt, hp))
    };

    let mut samples_uv = Vec::new();
    if is_inside(centroid) {
        samples_uv.push(centroid);
    }
    let du = u_max - u_min;
    let dv = v_max - v_min;
    if du > 1e-9 && dv > 1e-9 {
        for ix in 0..5 {
            for iy in 0..5 {
                let u = u_min + ((ix as f64 + 0.5) / 5.0) * du;
                let v = v_min + ((iy as f64 + 0.5) / 5.0) * dv;
                if is_inside([u, v]) {
                    samples_uv.push([u, v]);
                }
            }
        }
    }
    if samples_uv.is_empty() {
        let step_scale = du.min(dv).max(1e-3);
        for i in 0..outer_poly.len() {
            let a = outer_poly[i];
            let b = outer_poly[(i + 1) % outer_poly.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len <= 1e-9 {
                continue;
            }
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let n_in = [-dy / len, dx / len];
            for frac in [0.05, 0.25] {
                let cand = [
                    mid[0] + frac * step_scale * n_in[0],
                    mid[1] + frac * step_scale * n_in[1],
                ];
                if is_inside(cand) {
                    samples_uv.push(cand);
                    break;
                }
            }
        }
    }
    if samples_uv.is_empty() {
        samples_uv.push(centroid);
    }

    let mut pts_3d = Vec::with_capacity(samples_uv.len());
    for uv in samples_uv {
        pts_3d.push(profile.lift_point(uv, 0.0)?);
    }
    Ok(pts_3d)
}

fn resolve_face_plane_signed_dist(
    base: &LiveBodySlot,
    selector: &FaceSelector,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    fid: FeatureId,
) -> Result<f64, FeatureError> {
    let face_id = resolve_face_selector(&base.solid, &base.history, selector, fid)?;
    if let Ok((face_origin, face_normal)) = base.solid.face_plane_info(face_id) {
        let denom =
            n_hat[0] * face_normal[0] + n_hat[1] * face_normal[1] + n_hat[2] * face_normal[2];
        if denom.abs() <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} target face plane is perpendicular to extrusion normal"
            )));
        }
        let delta = [
            face_origin[0] - norm_profile.plane_origin[0],
            face_origin[1] - norm_profile.plane_origin[1],
            face_origin[2] - norm_profile.plane_origin[2],
        ];
        let signed_dist =
            (delta[0] * face_normal[0] + delta[1] * face_normal[1] + delta[2] * face_normal[2])
                / denom;
        if !signed_dist.is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} face intersection distance is non-finite"
            )));
        }
        return Ok(signed_dist);
    }

    // Curved / non-planar target face: raycast against target face triangles via BVH.
    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let origins = sample_profile_interior_points_3d(norm_profile)?;
    let mut best_fwd: Option<f64> = None;
    let mut best_bwd: Option<f64> = None;
    for orig in origins {
        for hit in bvh.ray_intersect_all(orig, n_hat, -f64::INFINITY, f64::INFINITY, 1e-6, 1e-6) {
            if mesh.triangle_faces.get(hit.triangle_index) != Some(&face_id) || !hit.t.is_finite() {
                continue;
            }
            if hit.t > 1e-4 {
                best_fwd = Some(best_fwd.map_or(hit.t, |cur| cur.min(hit.t)));
            } else if hit.t < -1e-4 {
                best_bwd = Some(best_bwd.map_or(hit.t, |cur| cur.max(hit.t)));
            }
        }
    }
    best_fwd.or(best_bwd).ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "extrude {fid} target surface {face_id:?} was not hit along extrusion normal"
        ))
    })
}

fn resolve_extrude_up_to_next(
    base: &LiveBodySlot,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    fid: FeatureId,
) -> Result<f64, FeatureError> {
    let dir_len = (n_hat[0] * n_hat[0] + n_hat[1] * n_hat[1] + n_hat[2] * n_hat[2]).sqrt();
    if !dir_len.is_finite() || dir_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext extrusion direction is degenerate"
        )));
    }
    let dir = [n_hat[0] / dir_len, n_hat[1] / dir_len, n_hat[2] / dir_len];
    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    if mesh.welded_triangles.is_empty() {
        return Err(FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext target solid has empty tessellation"
        )));
    }
    let bvh = TriangleBvh::from_mesh(&mesh.welded_positions, &mesh.welded_triangles);
    let origins = sample_profile_interior_points_3d(norm_profile)?;

    let mut best_hit: Option<(f64, FaceId, [f64; 3])> = None;
    for orig in origins {
        if let Some(hit) = bvh.ray_intersect(orig, dir, 1e-4, f64::INFINITY)
            && hit.t.is_finite()
            && hit.t > 1e-4
            && let Some(&face_id) = mesh.triangle_faces.get(hit.triangle_index)
        {
            let pt = [
                orig[0] + hit.t * dir[0],
                orig[1] + hit.t * dir[1],
                orig[2] + hit.t * dir[2],
            ];
            let is_closer = best_hit.is_none_or(|(best_t, _, _)| hit.t < best_t);
            if is_closer {
                best_hit = Some((hit.t, face_id, pt));
            }
        }
    }

    best_hit.map(|(t, _face_id, _pt)| t).ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "extrude {fid} UpToNext found no forward surface hit along extrusion direction"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_extrude_span_for_condition(
    fid: FeatureId,
    norm_profile: &Profile2d,
    n_hat: [f64; 3],
    target: FeatureTargetBody,
    cut: bool,
    symmetric: bool,
    distance_mm: f64,
    neg_depth: Option<f64>,
    end_condition: &ExtrudeEndCondition,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<(Profile2d, f64, bool), FeatureError> {
    match end_condition {
        ExtrudeEndCondition::Blind => {
            if let Some(d_neg) = neg_depth {
                if !d_neg.is_finite() || d_neg < 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} neg_depth must be finite and non-negative, got {d_neg}"
                    )));
                }
                if symmetric && d_neg > 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} cannot combine symmetric=true with positive neg_depth"
                    )));
                }
                if d_neg > 0.0 {
                    let shifted = shift_profile_along_normal(norm_profile, -d_neg)?;
                    Ok((shifted, distance_mm + d_neg, false))
                } else {
                    Ok((norm_profile.clone(), distance_mm, symmetric))
                }
            } else if cut && !symmetric {
                let target_bid = extrude_target_body_id(target);
                if let Some((s_min, s_max)) = project_body_along_normal(
                    slots.get(&target_bid),
                    norm_profile.plane_origin,
                    n_hat,
                ) && s_max <= 1e-6
                    && s_min < -1e-6
                {
                    let shifted = shift_profile_along_normal(norm_profile, -distance_mm)?;
                    Ok((shifted, distance_mm, false))
                } else {
                    Ok((norm_profile.clone(), distance_mm, false))
                }
            } else {
                Ok((norm_profile.clone(), distance_mm, symmetric))
            }
        }
        ExtrudeEndCondition::ThroughAll => {
            let target_bid = extrude_target_body_id(target);
            if slots.contains_key(&target_bid) {
                if let Some((s_min, s_max)) = project_body_along_normal(
                    slots.get(&target_bid),
                    norm_profile.plane_origin,
                    n_hat,
                ) {
                    if symmetric {
                        let lo = s_min.min(0.0) - 1.0;
                        let hi = s_max.max(0.0) + 1.0;
                        let shifted = shift_profile_along_normal(norm_profile, lo)?;
                        Ok((shifted, hi - lo, false))
                    } else if s_max > 0.0 {
                        Ok((norm_profile.clone(), s_max + 1.0, false))
                    } else {
                        let lo = s_min - 1.0;
                        let shifted = shift_profile_along_normal(norm_profile, lo)?;
                        Ok((shifted, (-lo).max(1.0), false))
                    }
                } else {
                    Ok((norm_profile.clone(), distance_mm.max(1.0), symmetric))
                }
            } else {
                if distance_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "extrude {fid} ThroughAll without existing target body requires positive distance_mm"
                    )));
                }
                Ok((norm_profile.clone(), distance_mm, symmetric))
            }
        }
        ExtrudeEndCondition::UpToFace(selector) => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let signed_dist =
                resolve_face_plane_signed_dist(base, selector, norm_profile, n_hat, fid)?;
            if signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToFace target plane coincides with sketch plane (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::UpToNext => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let signed_dist = resolve_extrude_up_to_next(base, norm_profile, n_hat, fid)?;
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::UpToVertex(v_sel) => {
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let v_pt = resolve_vertex_selector(&base.solid, &base.history, v_sel, fid)?;
            let delta = [
                v_pt[0] - norm_profile.plane_origin[0],
                v_pt[1] - norm_profile.plane_origin[1],
                v_pt[2] - norm_profile.plane_origin[2],
            ];
            let signed_dist = delta[0] * n_hat[0] + delta[1] * n_hat[1] + delta[2] * n_hat[2];
            if !signed_dist.is_finite() || signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} UpToVertex lies on the sketch plane (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
        ExtrudeEndCondition::OffsetFromSurface { face, offset_mm } => {
            if !offset_mm.is_finite() {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} OffsetFromSurface offset_mm must be finite, got {offset_mm}"
                )));
            }
            let target_bid = extrude_target_body_id(target);
            let base = slots
                .get(&target_bid)
                .ok_or(FeatureError::MissingBody(target_bid))?;
            let face_dist = resolve_face_plane_signed_dist(base, face, norm_profile, n_hat, fid)?;
            let signed_dist = face_dist + *offset_mm;
            if !signed_dist.is_finite() || signed_dist.abs() <= 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "extrude {fid} OffsetFromSurface produces zero depth (dist={signed_dist})"
                )));
            }
            if signed_dist > 0.0 {
                Ok((norm_profile.clone(), signed_dist, false))
            } else {
                let shifted = shift_profile_along_normal(norm_profile, signed_dist)?;
                Ok((shifted, -signed_dist, false))
            }
        }
    }
}

fn reflect_profile_loop_u(lp: &ProfileLoop2d) -> Result<ProfileLoop2d, FeatureError> {
    let mut segs = Vec::with_capacity(lp.segments.len());
    for seg in &lp.segments {
        let flipped = match seg {
            ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
                start: [-start[0], start[1]],
                end: [-end[0], end[1]],
            },
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => ProfileSegment2d::Arc {
                center: [-center[0], center[1]],
                radius: *radius,
                start_angle: PI - *start_angle,
                sweep: -*sweep,
            },
            ProfileSegment2d::Circle {
                center,
                radius,
                ccw,
            } => ProfileSegment2d::Circle {
                center: [-center[0], center[1]],
                radius: *radius,
                ccw: !*ccw,
            },
            ProfileSegment2d::Nurbs(nc) => {
                let ctrl: Vec<[f64; 3]> = nc
                    .control_points()
                    .iter()
                    .map(|&[wu, wv, w]| [-wu, wv, w])
                    .collect();
                ProfileSegment2d::Nurbs(
                    NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), ctrl)
                        .map_err(BrepError::from)?,
                )
            }
        };
        segs.push(flipped);
    }
    Ok(ProfileLoop2d::new(segs, lp.segment_ids.clone())?)
}

fn flip_profile_for_neg_normal(profile: &Profile2d) -> Result<Profile2d, FeatureError> {
    let neg_u = [-profile.u_axis[0], -profile.u_axis[1], -profile.u_axis[2]];
    let outer = reflect_profile_loop_u(&profile.outer)?;
    let mut holes = Vec::with_capacity(profile.holes.len());
    for hole in &profile.holes {
        holes.push(reflect_profile_loop_u(hole)?);
    }
    Ok(Profile2d::new(
        profile.plane_origin,
        neg_u,
        profile.v_axis,
        outer,
        holes,
    )?)
}

pub(super) fn build_extrude_tool_solid(
    fid: FeatureId,
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let base_profile = resolve_extrude_profile(ex, ctx)?;
    let profile = if let Some(t) = ex.thin_wall_mm {
        if !t.is_finite() || t <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "extrude {fid} thin_wall_mm must be finite and positive, got {t}"
            )));
        }
        if base_profile.holes.is_empty() && is_open_sketch_profile(&ex.profile, ctx.sketches) {
            base_profile
        } else {
            make_thin_wall_profile(&base_profile, t)?
        }
    } else {
        base_profile
    };

    let norm_profile = profile.validate_and_normalize()?;
    let n_hat = norm_profile.plane_normal()?;

    if let Some(ref dir2) = ex.direction2 {
        let (p1, d1, s1) = resolve_extrude_span_for_condition(
            fid,
            &norm_profile,
            n_hat,
            ex.target,
            ex.cut,
            false,
            ex.distance_mm,
            None,
            &ex.end_condition,
            ctx.slots,
        )?;
        let neg_n = [-n_hat[0], -n_hat[1], -n_hat[2]];
        let flipped_profile = flip_profile_for_neg_normal(&norm_profile)?;
        let (p2, d2, s2) = resolve_extrude_span_for_condition(
            fid,
            &flipped_profile,
            neg_n,
            ex.target,
            ex.cut,
            false,
            dir2.distance_mm,
            None,
            &dir2.end_condition,
            ctx.slots,
        )?;

        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let off1 = dot3(
            [
                p1.plane_origin[0] - norm_profile.plane_origin[0],
                p1.plane_origin[1] - norm_profile.plane_origin[1],
                p1.plane_origin[2] - norm_profile.plane_origin[2],
            ],
            n_hat,
        );
        let off2_neg = dot3(
            [
                p2.plane_origin[0] - norm_profile.plane_origin[0],
                p2.plane_origin[1] - norm_profile.plane_origin[1],
                p2.plane_origin[2] - norm_profile.plane_origin[2],
            ],
            neg_n,
        );
        let a1 = off1;
        let b1 = off1 + d1;
        let a2 = -(off2_neg + d2);
        let b2 = -off2_neg;

        if ex.draft_deg.is_none() && dir2.draft_deg.is_none() && !s1 && !s2 {
            if d2 <= 1e-6 {
                return kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin));
            }
            if d1 <= 1e-6 {
                return kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, origin));
            }
            if a1.max(a2) <= b1.min(b2) + 1e-6 {
                let lo = a1.min(a2);
                let hi = b1.max(b2);
                let shifted = shift_profile_along_normal(&norm_profile, lo)?;
                return kernel_extrude(&shifted, ExtrudeConfig::new(hi - lo, false, origin));
            }
        }

        if d1 <= 1e-6 && d2 <= 1e-6 {
            return kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin));
        }
        if d2 <= 1e-6 {
            return if let Some(draft_deg) = ex.draft_deg {
                kernel_extrude_drafted(&p1, d1, s1, draft_deg, origin)
            } else {
                kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin))
            };
        }
        if d1 <= 1e-6 {
            return if let Some(draft2) = dir2.draft_deg {
                kernel_extrude_drafted(&p2, d2, s2, draft2, origin)
            } else {
                kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, origin))
            };
        }

        let (solid1, hist1) = if let Some(draft_deg) = ex.draft_deg {
            kernel_extrude_drafted(&p1, d1, s1, draft_deg, origin)?
        } else {
            kernel_extrude(&p1, ExtrudeConfig::new(d1, s1, origin))?
        };
        let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
        let (solid2, hist2) = if let Some(draft2) = dir2.draft_deg {
            kernel_extrude_drafted(&p2, d2, s2, draft2, step_origin)?
        } else {
            kernel_extrude(&p2, ExtrudeConfig::new(d2, s2, step_origin))?
        };
        let (merged, mut bool_hist) = if (a1 - b2).abs() <= 1e-6 {
            kernel_sew_flush_solids(&solid1, &solid2, p1.plane_origin, n_hat, step_origin)?
        } else {
            kernel_boolean(&solid1, &solid2, BooleanOp::Union)?
        };
        enrich_step_history(
            Some((&solid1, std::slice::from_ref(&hist1))),
            Some((&solid2, std::slice::from_ref(&hist2))),
            &merged,
            step_origin,
            HistoryRoleKind::Boolean,
            &mut bool_hist,
        )?;
        return Ok((merged, bool_hist));
    }

    let (work_profile, effective_dist, effective_sym) = resolve_extrude_span_for_condition(
        fid,
        &norm_profile,
        n_hat,
        ex.target,
        ex.cut,
        ex.symmetric,
        ex.distance_mm,
        ex.neg_depth,
        &ex.end_condition,
        ctx.slots,
    )?;

    if let Some(draft_deg) = ex.draft_deg {
        kernel_extrude_drafted(
            &work_profile,
            effective_dist,
            effective_sym,
            draft_deg,
            origin,
        )
    } else {
        kernel_extrude(
            &work_profile,
            ExtrudeConfig::new(effective_dist, effective_sym, origin),
        )
    }
}

pub(super) fn eval_extrude_feature(
    fid: FeatureId,
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let (tool_solid, tool_hist) = build_extrude_tool_solid(fid, ex, ctx, origin)?;

    apply_generative_target(
        ex.target, ex.cut, ex.role, fid, origin, tool_solid, tool_hist, ctx.slots,
    )
}

fn is_open_sketch_profile(source: &ProfileSource, sketches: &BTreeMap<String, Sketch2d>) -> bool {
    let ProfileSource::Sketch { name, .. } = source else {
        return false;
    };
    let Some(sk) = sketches.get(name) else {
        return false;
    };
    calibr_sketch::extract_profiles(sk)
        .map(|p| p.is_empty())
        .unwrap_or(true)
}

fn resolve_extrude_profile(
    ex: &ExtrudeOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<Profile2d, FeatureError> {
    if let Some(t) = ex.thin_wall_mm
        && let ProfileSource::Sketch { name, .. } = &ex.profile
        && let Some(sk) = ctx.sketches.get(name)
        && is_open_sketch_profile(&ex.profile, ctx.sketches)
    {
        return thicken_open_sketch(sk, t);
    }
    resolve_profile(&ex.profile, ctx.sketch_registry, ctx.sketches, ctx.datums)
}

fn thicken_open_sketch(
    sketch: &Sketch2d,
    wall_thickness_mm: f64,
) -> Result<Profile2d, FeatureError> {
    if !wall_thickness_mm.is_finite() || wall_thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "thin_wall_mm must be finite and positive, got {wall_thickness_mm}"
        )));
    }
    let mut raw_lines: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for seg in sketch.segments.values() {
        if seg.is_construction {
            continue;
        }
        if let SketchSegmentKind::Line { start, end } = seg.kind {
            raw_lines.push((start, end));
        }
    }
    if raw_lines.is_empty() {
        return Err(FeatureError::InvalidParameter(
            "open sketch thin-wall extrude requires at least one non-construction line segment"
                .to_string(),
        ));
    }

    // Chain connected line segments into an ordered polyline.
    let mut chain: Vec<[f64; 2]> = vec![raw_lines[0].0, raw_lines[0].1];
    let mut used = vec![false; raw_lines.len()];
    used[0] = true;
    loop {
        let mut extended = false;
        let tail = chain[chain.len() - 1];
        for (idx, &(a, b)) in raw_lines.iter().enumerate() {
            if used[idx] {
                continue;
            }
            if (a[0] - tail[0]).hypot(a[1] - tail[1]) <= 1e-6 {
                chain.push(b);
                used[idx] = true;
                extended = true;
                break;
            } else if (b[0] - tail[0]).hypot(b[1] - tail[1]) <= 1e-6 {
                chain.push(a);
                used[idx] = true;
                extended = true;
                break;
            }
        }
        if !extended {
            break;
        }
    }

    let half_t = 0.5 * wall_thickness_mm;
    let m = chain.len();
    let mut left_side: Vec<[f64; 2]> = Vec::with_capacity(m);
    let mut right_side: Vec<[f64; 2]> = Vec::with_capacity(m);
    for i in 0..m {
        let n_avg = if i == 0 {
            seg_left_normal(chain[0], chain[1])?
        } else if i + 1 == m {
            seg_left_normal(chain[m - 2], chain[m - 1])?
        } else {
            let n0 = seg_left_normal(chain[i - 1], chain[i])?;
            let n1 = seg_left_normal(chain[i], chain[i + 1])?;
            let sx = n0[0] + n1[0];
            let sy = n0[1] + n1[1];
            let len = sx.hypot(sy);
            if len <= 1e-9 {
                n0
            } else {
                let cos_half = (n0[0] * sx + n0[1] * sy) / len;
                let scale = if cos_half.abs() > 0.2 {
                    1.0 / cos_half
                } else {
                    1.0
                };
                [(sx / len) * scale, (sy / len) * scale]
            }
        };
        left_side.push([
            chain[i][0] + half_t * n_avg[0],
            chain[i][1] + half_t * n_avg[1],
        ]);
        right_side.push([
            chain[i][0] - half_t * n_avg[0],
            chain[i][1] - half_t * n_avg[1],
        ]);
    }

    let mut poly = Vec::with_capacity(2 * m);
    poly.extend_from_slice(&right_side);
    for p in left_side.into_iter().rev() {
        poly.push(p);
    }
    let outer = ProfileLoop2d::polygon(&poly)?;
    Ok(Profile2d::new(
        sketch.plane.origin,
        sketch.plane.u_axis,
        sketch.plane.v_axis,
        outer,
        Vec::new(),
    )?)
}

fn seg_left_normal(a: [f64; 2], b: [f64; 2]) -> Result<[f64; 2], FeatureError> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= 1e-9 {
        return Err(FeatureError::InvalidParameter(
            "degenerate zero-length segment in open thin-wall sketch".to_string(),
        ));
    }
    Ok([-dy / len, dx / len])
}

fn rotate_vec3_around_axis(v: [f64; 3], axis: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let (s, c) = angle_rad.sin_cos();
    let k_dot_v = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let k_cross_v = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

fn rotate_point_around_axis(
    p: [f64; 3],
    origin: [f64; 3],
    axis_unit: [f64; 3],
    angle_rad: f64,
) -> [f64; 3] {
    let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    let rot = rotate_vec3_around_axis(rel, axis_unit, angle_rad);
    [origin[0] + rot[0], origin[1] + rot[1], origin[2] + rot[2]]
}

pub(super) fn build_revolve_tool_solid(
    fid: FeatureId,
    rev: &RevolveOp,
    ctx: &WaveEvalCtx<'_>,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let base_profile = if let Some(t) = rev.thin_wall_mm
        && let ProfileSource::Sketch { name, .. } = &rev.profile
        && let Some(sk) = ctx.sketches.get(name)
        && is_open_sketch_profile(&rev.profile, ctx.sketches)
    {
        thicken_open_sketch(sk, t)?
    } else {
        resolve_profile(&rev.profile, ctx.sketch_registry, ctx.sketches, ctx.datums)?
    };
    let profile = if let Some(t) = rev.thin_wall_mm {
        if !t.is_finite() || t <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "revolve {fid} thin_wall_mm must be finite and positive, got {t}"
            )));
        }
        if base_profile.holes.is_empty() && is_open_sketch_profile(&rev.profile, ctx.sketches) {
            base_profile
        } else {
            make_thin_wall_profile(&base_profile, t)?
        }
    } else {
        base_profile
    };

    let ax_len = (rev.axis_dir[0] * rev.axis_dir[0]
        + rev.axis_dir[1] * rev.axis_dir[1]
        + rev.axis_dir[2] * rev.axis_dir[2])
        .sqrt();
    if !ax_len.is_finite() || ax_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} axis_dir has zero length"
        )));
    }
    let axis_unit = [
        rev.axis_dir[0] / ax_len,
        rev.axis_dir[1] / ax_len,
        rev.axis_dir[2] / ax_len,
    ];

    let sweep_angle = match &rev.end_condition {
        None | Some(ExtrudeEndCondition::Blind) => rev.angle_rad,
        Some(ExtrudeEndCondition::UpToFace(selector)) => {
            resolve_revolve_up_to_face_angle(fid, rev, &profile, axis_unit, selector, ctx.slots)?
        }
        Some(other) => {
            return Err(FeatureError::UnsupportedFeature(format!(
                "revolve {fid} does not support end_condition {other:?}"
            )));
        }
    };

    let work_profile = if rev.symmetric && sweep_angle < std::f64::consts::TAU - 1e-6 {
        let half = -0.5 * sweep_angle;
        Profile2d::new(
            rotate_point_around_axis(profile.plane_origin, rev.axis_origin_mm, axis_unit, half),
            rotate_vec3_around_axis(profile.u_axis, axis_unit, half),
            rotate_vec3_around_axis(profile.v_axis, axis_unit, half),
            profile.outer.clone(),
            profile.holes.clone(),
        )?
    } else {
        profile
    };

    kernel_revolve(
        &work_profile,
        RevolveConfig::new(rev.axis_origin_mm, rev.axis_dir, sweep_angle, origin),
    )
}

fn resolve_revolve_up_to_face_angle(
    fid: FeatureId,
    rev: &RevolveOp,
    profile: &Profile2d,
    axis_unit: [f64; 3],
    selector: &FaceSelector,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<f64, FeatureError> {
    let target_bid = extrude_target_body_id(rev.target);
    let base = slots
        .get(&target_bid)
        .ok_or(FeatureError::MissingBody(target_bid))?;
    let face_id = resolve_face_selector(&base.solid, &base.history, selector, fid)?;
    let (face_origin, face_normal) = base.solid.face_plane_info(face_id)?;
    let n_len = (face_normal[0] * face_normal[0]
        + face_normal[1] * face_normal[1]
        + face_normal[2] * face_normal[2])
        .sqrt();
    if !n_len.is_finite() || n_len <= 1e-12 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target face has degenerate normal"
        )));
    }
    let nf = [
        face_normal[0] / n_len,
        face_normal[1] / n_len,
        face_normal[2] / n_len,
    ];
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

    let mut candidates_p0 = vec![profile_centroid_3d(profile)];
    if let Ok(samples) = sample_profile_interior_points_3d(profile) {
        candidates_p0.extend(samples);
    }
    let chosen = candidates_p0.into_iter().find_map(|p0| {
        let rel = sub3(p0, rev.axis_origin_mm);
        let d_ax = dot3(rel, axis_unit);
        let u_vec = [
            rel[0] - d_ax * axis_unit[0],
            rel[1] - d_ax * axis_unit[1],
            rel[2] - d_ax * axis_unit[2],
        ];
        let u_len = dot3(u_vec, u_vec).sqrt();
        if u_len > 1e-6 {
            let c_center = [
                rev.axis_origin_mm[0] + d_ax * axis_unit[0],
                rev.axis_origin_mm[1] + d_ax * axis_unit[1],
                rev.axis_origin_mm[2] + d_ax * axis_unit[2],
            ];
            Some((c_center, u_vec))
        } else {
            None
        }
    });
    let Some((c_center, u_vec)) = chosen else {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace profile lies entirely on the revolution axis"
        )));
    };
    let v_vec = [
        axis_unit[1] * u_vec[2] - axis_unit[2] * u_vec[1],
        axis_unit[2] * u_vec[0] - axis_unit[0] * u_vec[2],
        axis_unit[0] * u_vec[1] - axis_unit[1] * u_vec[0],
    ];

    let a = dot3(u_vec, nf);
    let b = dot3(v_vec, nf);
    let d = dot3(sub3(face_origin, c_center), nf);
    let r_amp = a.hypot(b);
    if !r_amp.is_finite() || r_amp <= 1e-9 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target plane is parallel to profile revolution circle"
        )));
    }
    let ratio = d / r_amp;
    if !ratio.is_finite() || ratio.abs() > 1.0 + 1e-6 {
        return Err(FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace target plane does not intersect profile revolution circle"
        )));
    }

    let phi = b.atan2(a);
    let delta = ratio.clamp(-1.0, 1.0).acos();
    let mut angles = Vec::new();
    for raw in [phi + delta, phi - delta] {
        let mut ang = raw.rem_euclid(TAU);
        if ang <= 1e-6 {
            ang += TAU;
        }
        if !angles
            .iter()
            .any(|existing: &f64| (*existing - ang).abs() <= 1e-6)
        {
            angles.push(ang);
        }
    }
    angles.sort_by(f64::total_cmp);

    let mesh = base
        .solid
        .model
        .tessellate_solid(base.solid.solid, TessellationLod::Fine)?;
    let face_tris: Vec<[[f64; 3]; 3]> = mesh
        .welded_triangles
        .iter()
        .zip(mesh.triangle_faces.iter())
        .filter_map(|(&[ia, ib, ic], &tri_fid)| {
            if tri_fid == face_id {
                Some([
                    mesh.welded_positions[ia],
                    mesh.welded_positions[ib],
                    mesh.welded_positions[ic],
                ])
            } else {
                None
            }
        })
        .collect();
    let face_bvh = TriangleBvh::build(&face_tris);
    let hit_point_at = |ang: f64| -> [f64; 3] {
        let (s, c) = ang.sin_cos();
        [
            c_center[0] + c * u_vec[0] + s * v_vec[0],
            c_center[1] + c * u_vec[1] + s * v_vec[1],
            c_center[2] + c * u_vec[2] + s * v_vec[2],
        ]
    };

    if !face_bvh.is_empty() {
        for &ang in &angles {
            let p_hit = hit_point_at(ang);
            if let Some(closest) = face_bvh.point_distance_sq(p_hit)
                && closest.distance_sq <= 1e-2
            {
                return Ok(ang);
            }
        }
    }

    angles.into_iter().next().ok_or_else(|| {
        FeatureError::InvalidParameter(format!(
            "revolve {fid} UpToFace yielded no valid sweep angle"
        ))
    })
}

pub(super) fn eval_revolve_feature(
    fid: FeatureId,
    rev: &RevolveOp,
    ctx: &WaveEvalCtx<'_>,
) -> Result<EvalOutput, FeatureError> {
    let origin = OriginFeature::new(fid.0, 0);
    let (tool_solid, tool_hist) = build_revolve_tool_solid(fid, rev, ctx, origin)?;

    apply_generative_target(
        rev.target, rev.cut, rev.role, fid, origin, tool_solid, tool_hist, ctx.slots,
    )
}

fn project_body_along_normal(
    slot: Option<&LiveBodySlot>,
    origin: [f64; 3],
    n_hat: [f64; 3],
) -> Option<(f64, f64)> {
    let base = slot?;
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for vid in base.solid.vertex_ids() {
        if let Some(v) = base.solid.model.vertices.get(vid) {
            let p = v.point;
            let s = (p[0] - origin[0]) * n_hat[0]
                + (p[1] - origin[1]) * n_hat[1]
                + (p[2] - origin[2]) * n_hat[2];
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
    }
    (s_min.is_finite() && s_max.is_finite()).then_some((s_min, s_max))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_generative_target(
    target: FeatureTargetBody,
    cut: bool,
    role: BodyRole,
    fid: FeatureId,
    origin: OriginFeature,
    tool_solid: KernelSolid,
    tool_hist: EvolutionHistory,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
) -> Result<EvalOutput, FeatureError> {
    match target {
        FeatureTargetBody::NewBody(bid) => {
            if cut {
                return Err(FeatureError::InvalidParameter(format!(
                    "cut feature {fid} cannot target NewBody({bid})"
                )));
            }
            if slots.contains_key(&bid) {
                return Err(FeatureError::InvalidParameter(format!(
                    "feature {fid} explicitly sets `merge=false`/`mode=new` on occupied body {bid}; set `merge=true` (or omit `merge`) to union into body {bid}, or target a distinct `body=<next>`"
                )));
            }
            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    role: Some(role),
                    solid: tool_solid,
                    history: vec![tool_hist.clone()],
                }],
                emitted_histories: vec![tool_hist],
                ..EvalOutput::empty(fid)
            })
        }
        FeatureTargetBody::MergeInto(bid) | FeatureTargetBody::Auto(bid) => {
            let Some(base) = slots.get(&bid) else {
                if cut {
                    return Err(FeatureError::MissingBody(bid));
                }
                return Ok(EvalOutput {
                    updated_bodies: vec![UpdatedBody {
                        id: bid,
                        name: None,
                        role: Some(role),
                        solid: tool_solid,
                        history: vec![tool_hist.clone()],
                    }],
                    emitted_histories: vec![tool_hist],
                    ..EvalOutput::empty(fid)
                });
            };

            let bool_op = if cut {
                BooleanOp::Difference
            } else {
                BooleanOp::Union
            };
            let tool_chain = [tool_hist.clone()];
            let (out_solid, mut bool_hist) = kernel_boolean(&base.solid, &tool_solid, bool_op)?;
            let step_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(1));
            enrich_step_history(
                Some((&base.solid, &base.history)),
                Some((&tool_solid, &tool_chain)),
                &out_solid,
                step_origin,
                HistoryRoleKind::Boolean,
                &mut bool_hist,
            )?;
            let mut next_chain = base.history.clone();
            next_chain.push(bool_hist.clone());
            Ok(EvalOutput {
                updated_bodies: vec![UpdatedBody {
                    id: bid,
                    name: None,
                    role: None,
                    solid: out_solid,
                    history: next_chain,
                }],
                emitted_histories: vec![tool_hist, bool_hist],
                ..EvalOutput::empty(fid)
            })
        }
    }
}

pub(super) fn resolve_hole_entry_and_dir(
    fid: FeatureId,
    on_face: Option<&calibr_model::EntityAnchor>,
    entry_point_mm: Option<[f64; 3]>,
    face_offset_uv_mm: Option<[f64; 2]>,
    direction: Option<[f64; 3]>,
    base: &LiveBodySlot,
) -> Result<([f64; 3], [f64; 3]), FeatureError> {
    if let Some(anchor) = on_face {
        let face_id = base.solid.resolve_face_anchor(&base.history, anchor, fid)?;
        let (face_origin, out_normal) = base.solid.face_plane_info(face_id)?;
        let sig = base.solid.face_signature(face_id)?;

        let mut entry = entry_point_mm.unwrap_or(sig.centroid);
        if let Some(uv_off) = face_offset_uv_mm {
            let (prof, _) = base.solid.planar_face_profile(face_id)?;
            entry[0] += uv_off[0] * prof.u_axis[0] + uv_off[1] * prof.v_axis[0];
            entry[1] += uv_off[0] * prof.u_axis[1] + uv_off[1] * prof.v_axis[1];
            entry[2] += uv_off[0] * prof.u_axis[2] + uv_off[1] * prof.v_axis[2];
        }
        // Project explicit/offset entry point cleanly onto the resolved entry plane.
        let dist_to_plane = (entry[0] - face_origin[0]) * out_normal[0]
            + (entry[1] - face_origin[1]) * out_normal[1]
            + (entry[2] - face_origin[2]) * out_normal[2];
        entry = [
            entry[0] - dist_to_plane * out_normal[0],
            entry[1] - dist_to_plane * out_normal[1],
            entry[2] - dist_to_plane * out_normal[2],
        ];
        let dir = direction.unwrap_or([-out_normal[0], -out_normal[1], -out_normal[2]]);
        Ok((entry, dir))
    } else {
        let entry = entry_point_mm.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing entry_point_mm"))
        })?;
        let dir = direction.ok_or_else(|| {
            FeatureError::InvalidParameter(format!("hole {fid} missing direction"))
        })?;
        Ok((entry, dir))
    }
}

pub(super) fn hole_bore_and_seat_info(h: &HoleOp) -> (f64, f64, bool) {
    match h.kind {
        HoleKindSpec::Simple {
            diameter_mm,
            depth_mm,
            ..
        } => (diameter_mm, 0.0, depth_mm.is_some()),
        HoleKindSpec::Counterbore {
            diameter_mm,
            depth_mm,
            cbore_depth_mm,
            ..
        } => (diameter_mm, cbore_depth_mm.max(0.0), depth_mm.is_some()),
        HoleKindSpec::Countersink {
            diameter_mm,
            depth_mm,
            csink_diameter_mm,
            csink_angle_rad,
        } => {
            let half_tan = (0.5 * csink_angle_rad).tan();
            let front = if half_tan.is_finite() && half_tan > 1e-6 {
                (0.5 * (csink_diameter_mm - diameter_mm) / half_tan).max(0.0)
            } else {
                0.0
            };
            (diameter_mm, front, depth_mm.is_some())
        }
        HoleKindSpec::Tapped {
            minor_diameter_mm,
            depth_mm,
            ..
        } => (minor_diameter_mm, 0.0, depth_mm.is_some()),
        HoleKindSpec::Teardrop {
            diameter_mm,
            depth_mm,
            ..
        } => (diameter_mm, 0.0, depth_mm.is_some()),
    }
}

pub(super) fn eval_boolean_feature(
    fid: FeatureId,
    b: &BooleanOpSpec,
    slots: &BTreeMap<BodyId, LiveBodySlot>,
    origin: OriginFeature,
) -> Result<EvalOutput, FeatureError> {
    if b.target_body == b.tool_body {
        return Err(FeatureError::InvalidParameter(format!(
            "boolean feature {fid} cannot use identical target and tool body {}",
            b.target_body
        )));
    }
    let target = slots
        .get(&b.target_body)
        .ok_or(FeatureError::MissingBody(b.target_body))?;
    let tool = slots
        .get(&b.tool_body)
        .ok_or(FeatureError::MissingBody(b.tool_body))?;

    let op = match b.op {
        BooleanKind::Union => BooleanOp::Union,
        BooleanKind::Difference => BooleanOp::Difference,
        BooleanKind::Intersection => BooleanOp::Intersection,
    };
    let (out_solid, mut hist) = kernel_boolean(&target.solid, &tool.solid, op)?;
    enrich_step_history(
        Some((&target.solid, &target.history)),
        Some((&tool.solid, &tool.history)),
        &out_solid,
        origin,
        HistoryRoleKind::Boolean,
        &mut hist,
    )?;

    let mut next_chain = target.history.clone();
    next_chain.push(hist.clone());
    let removed = if b.consume_tool {
        vec![b.tool_body]
    } else {
        Vec::new()
    };

    Ok(EvalOutput {
        updated_bodies: vec![UpdatedBody {
            id: b.target_body,
            name: None,
            role: None,
            solid: out_solid,
            history: next_chain,
        }],
        removed_bodies: removed,
        emitted_histories: vec![hist],
        ..EvalOutput::empty(fid)
    })
}
