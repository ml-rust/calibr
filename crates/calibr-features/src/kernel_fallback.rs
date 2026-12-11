//! Fallback perturbation and sequential batching implementations for kernel boolean and chamfer operations.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{
    BooleanOp, BrepError, BrepModel, EdgeId, EvolutionHistory, OriginFeature, SolidId, TopoTag,
    VertexId, boolean_solids, chamfer_edges,
};

use super::*;

/// Finalizes boolean output model and evolution history into verified kernel solids.
pub(crate) fn finalize_boolean_output(
    out_model: BrepModel,
    hist: EvolutionHistory,
) -> Result<(Vec<KernelSolid>, EvolutionHistory), FeatureError> {
    let solid_ids: Vec<SolidId> = out_model.solids.iter().map(|(sid, _)| sid).collect();
    if solid_ids.is_empty() {
        return Err(FeatureError::NonManifold(
            "boolean operation produced empty geometry".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(solid_ids.len());
    if solid_ids.len() == 1 {
        let ks = KernelSolid::new(out_model, solid_ids[0])?;
        ks.validate()?;
        out.push(ks);
    } else {
        for sid in solid_ids {
            let ks = KernelSolid::new(out_model.clone(), sid)?;
            ks.validate()?;
            out.push(ks);
        }
    }
    Ok((out, hist))
}

/// Computes deterministic translation perturbation offsets for robust boolean evaluation.
pub(crate) fn boolean_perturbation_offsets(a: &KernelSolid, b: &KernelSolid) -> Vec<[f64; 3]> {
    const AXES_1UM: [[f64; 3]; 6] = [
        [1e-3, 0.0, 0.0],
        [-1e-3, 0.0, 0.0],
        [0.0, 1e-3, 0.0],
        [0.0, -1e-3, 0.0],
        [0.0, 0.0, 1e-3],
        [0.0, 0.0, -1e-3],
    ];
    const AXES_SKEWED_1UM: [[f64; 3]; 6] = [
        [1e-3, 1.3e-4, 1.7e-4],
        [-1e-3, 1.3e-4, 1.7e-4],
        [1.3e-4, 1e-3, 1.7e-4],
        [1.3e-4, -1e-3, 1.7e-4],
        [1.3e-4, 1.7e-4, 1e-3],
        [1.3e-4, 1.7e-4, -1e-3],
    ];
    const OCTANTS_300NM: [[f64; 3]; 8] = [
        [2.3e-4, 2.9e-4, 3.1e-4],
        [-2.3e-4, -2.9e-4, -3.1e-4],
        [2.3e-4, -2.9e-4, 3.1e-4],
        [-2.3e-4, 2.9e-4, -3.1e-4],
        [2.3e-4, 2.9e-4, -3.1e-4],
        [-2.3e-4, -2.9e-4, 3.1e-4],
        [2.3e-4, -2.9e-4, -3.1e-4],
        [-2.3e-4, 2.9e-4, 3.1e-4],
    ];

    let to_a_unit = match (a.mass_properties(1.0), b.mass_properties(1.0)) {
        (Ok(ma), Ok(mb)) => {
            let diff = sub3(ma.centroid, mb.centroid);
            let len = norm3(diff);
            if len.is_finite() && len > 1e-9 {
                Some(scale3(diff, 1.0 / len))
            } else {
                None
            }
        }
        _ => None,
    };

    let push_ordered = |out: &mut Vec<[f64; 3]>, candidates: &[[f64; 3]], scale: f64| {
        let mut indexed: Vec<(usize, [f64; 3])> = candidates.iter().copied().enumerate().collect();
        if let Some(u) = to_a_unit {
            indexed.sort_by(|(ia, da), (ib, db)| {
                dot3(*db, u)
                    .total_cmp(&dot3(*da, u))
                    .then_with(|| ia.cmp(ib))
            });
        }
        for (_, v) in indexed {
            out.push(scale3(v, scale));
        }
    };

    let mut offsets = Vec::with_capacity(32);
    // 1. Pure axis-aligned shifts first so flush X/Y/Z mating planes penetrate cleanly while
    //    keeping coaxial cylinders/bores aligned (avoiding crescent sliver intersections).
    push_ordered(&mut offsets, &AXES_1UM, 1.0);
    // 2. Axis-dominant shifts with tiny transverse skew when side faces are also coplanar.
    push_ordered(&mut offsets, &AXES_SKEWED_1UM, 1.0);
    // 3. Centroid-to-centroid shifts for oblique / non-axis-aligned mating faces.
    if let Some(u) = to_a_unit {
        offsets.push(scale3(u, 1e-3));
        if let Ok((t1, t2)) = orthonormal_basis_from_normal(u) {
            let skew = add3(scale3(t1, 1.1e-4), scale3(t2, 1.3e-4));
            offsets.push(add3(scale3(u, 1e-3), skew));
        }
        offsets.push(scale3(u, 3e-4));
    }
    // 4. Deterministic 8-octant probes at ~0.3 um and ~0.9 um scales.
    push_ordered(&mut offsets, &OCTANTS_300NM, 1.0);
    push_ordered(&mut offsets, &OCTANTS_300NM, 3.0);
    offsets
}

/// Remaps evolution history from a perturbed tool solid back to original entity tags.
pub(crate) fn remap_perturbed_tool_history(
    xform_hist: &EvolutionHistory,
    bool_hist: &mut EvolutionHistory,
) {
    let mut face_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for fe in &xform_hist.faces {
        if let [shifted_fid] = fe.results.as_slice() {
            face_map.insert(
                TopoTag::from_face(1, *shifted_fid),
                TopoTag::new(1, fe.source.index, fe.source.generation),
            );
        }
    }
    for fe in &mut bool_hist.faces {
        if let Some(&orig_tag) = face_map.get(&fe.source) {
            fe.source = orig_tag;
        }
    }

    let mut edge_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for ee in &xform_hist.edges {
        if let [shifted_eid] = ee.results.as_slice() {
            edge_map.insert(
                TopoTag::from_edge(1, *shifted_eid),
                TopoTag::new(1, ee.source.index, ee.source.generation),
            );
        }
    }
    for ee in &mut bool_hist.edges {
        if let Some(&orig_tag) = edge_map.get(&ee.source) {
            ee.source = orig_tag;
        }
    }

    let mut vert_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for ve in &xform_hist.vertices {
        if let [shifted_vid] = ve.results.as_slice() {
            vert_map.insert(
                TopoTag::from_vertex(1, *shifted_vid),
                TopoTag::new(1, ve.source.index, ve.source.generation),
            );
        }
    }
    for ve in &mut bool_hist.vertices {
        if let Some(&orig_tag) = vert_map.get(&ve.source) {
            ve.source = orig_tag;
        }
    }
}

/// Retries boolean solid evaluation with deterministic sub-micron tool offsets when flush contacts fail.
pub(crate) fn boolean_solids_perturbed_fallback(
    a: &KernelSolid,
    b: &KernelSolid,
    op: BooleanOp,
    orig_err: BrepError,
) -> Result<(Vec<KernelSolid>, EvolutionHistory), FeatureError> {
    // Flush coplanar or coaxial contacts can trigger deterministic ray-cast parity grazing in
    // `cadr::brep::boolean_solids`. Try deterministic sub-micron translations of the tool solid
    // (first along the centroid-to-centroid axis so flush faces overlap cleanly, then across all
    // 8 octants), preferring a single connected watertight manifold solid before falling back.
    let offsets = boolean_perturbation_offsets(a, b);
    let mut multi_fallback: Option<(Vec<KernelSolid>, EvolutionHistory)> = None;

    for delta in offsets {
        let xform = KernelTransform::translation(delta);
        let Ok((shifted_b, xform_hist)) = transform_solid(b, &xform, OriginFeature::new(0, 0))
        else {
            continue;
        };
        let Ok((out_model, hist)) =
            boolean_solids(&a.model, a.solid, &shifted_b.model, shifted_b.solid, op)
        else {
            continue;
        };
        let Ok((solids, mut hist)) = finalize_boolean_output(out_model, hist) else {
            continue;
        };
        remap_perturbed_tool_history(&xform_hist, &mut hist);
        if solids.len() == 1 {
            return Ok((solids, hist));
        }
        if multi_fallback.is_none() {
            multi_fallback = Some((solids, hist));
        }
    }

    match multi_fallback {
        Some(res) => Ok(res),
        None => Err(orig_err.into()),
    }
}

/// Partitions `edges` into deterministic vertex-disjoint matchings and applies `chamfer_edges`
/// sequentially when a 3-valent planar all-edge chamfer splits into multiple shells in `cadr-brep`.
pub(crate) fn chamfer_vertex_disjoint_batches(
    target: &KernelSolid,
    edges: &[EdgeId],
    d1: f64,
    d2: f64,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let mut batches: Vec<Vec<(EdgeId, [f64; 3])>> = Vec::new();
    let mut batch_vertices: Vec<BTreeSet<VertexId>> = Vec::new();

    for &eid in edges {
        let edge = target
            .model
            .edges
            .get(eid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {eid:?}")))?;
        let mid = target.edge_midpoint(eid)?;
        let mut placed = false;
        for (b_idx, used) in batch_vertices.iter_mut().enumerate() {
            if !used.contains(&edge.start) && !used.contains(&edge.end) {
                used.insert(edge.start);
                used.insert(edge.end);
                batches[b_idx].push((eid, mid));
                placed = true;
                break;
            }
        }
        if !placed {
            let mut used = BTreeSet::new();
            used.insert(edge.start);
            used.insert(edge.end);
            batch_vertices.push(used);
            batches.push(vec![(eid, mid)]);
        }
    }

    if batches.len() <= 1 {
        return Err(FeatureError::Kernel(BrepError::BooleanError(
            "chamfer edges already vertex-disjoint".to_string(),
        )));
    }

    let mut current = target.clone();
    let mut combined_hist: Option<EvolutionHistory> = None;
    let tol = (d1.max(d2) * 0.25).clamp(1e-2, 1.0);

    for (idx, batch) in batches.iter().enumerate() {
        let resolved_ids: Vec<EdgeId> = if idx == 0 {
            batch.iter().map(|(eid, _)| *eid).collect()
        } else {
            let mut ids = Vec::with_capacity(batch.len());
            let mut seen = BTreeSet::new();
            for &(_, target_mid) in batch {
                let mut best: Option<(EdgeId, f64)> = None;
                for cand in current.edge_ids() {
                    if seen.contains(&cand) {
                        continue;
                    }
                    let Ok(cmid) = current.edge_midpoint(cand) else {
                        continue;
                    };
                    let dist = ((cmid[0] - target_mid[0]).powi(2)
                        + (cmid[1] - target_mid[1]).powi(2)
                        + (cmid[2] - target_mid[2]).powi(2))
                    .sqrt();
                    if dist <= tol && best.is_none_or(|(_, bd)| dist < bd) {
                        best = Some((cand, dist));
                    }
                }
                if let Some((eid, _)) = best {
                    seen.insert(eid);
                    ids.push(eid);
                }
            }
            ids
        };

        if resolved_ids.is_empty() {
            continue;
        }

        let mut next_model = current.model.clone();
        let (solid, mut hist) =
            chamfer_edges(&mut next_model, current.solid, &resolved_ids, d1, d2)?;
        let next_ks = KernelSolid::new(next_model, solid)?;
        next_ks.validate()?;
        if let Some(prev) = combined_hist.as_ref() {
            compose_batch_history(prev, &mut hist);
        }
        current = next_ks;
        combined_hist = Some(hist);
    }

    Ok((current, combined_hist.unwrap_or_default()))
}

/// Composes evolution history across sequential chamfer batch steps.
pub(crate) fn compose_batch_history(prev: &EvolutionHistory, next: &mut EvolutionHistory) {
    let mut face_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for fe in &prev.faces {
        for &res_fid in &fe.results {
            face_map.insert(TopoTag::from_face(0, res_fid), fe.source);
        }
    }
    for fe in &mut next.faces {
        if let Some(&orig_tag) = face_map.get(&fe.source) {
            fe.source = orig_tag;
        }
    }

    let mut edge_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for ee in &prev.edges {
        for &res_eid in &ee.results {
            edge_map.insert(TopoTag::from_edge(0, res_eid), ee.source);
        }
    }
    for ee in &mut next.edges {
        if let Some(&orig_tag) = edge_map.get(&ee.source) {
            ee.source = orig_tag;
        }
    }

    let mut vert_map: BTreeMap<TopoTag, TopoTag> = BTreeMap::new();
    for ve in &prev.vertices {
        for &res_vid in &ve.results {
            vert_map.insert(TopoTag::from_vertex(0, res_vid), ve.source);
        }
    }
    for ve in &mut next.vertices {
        if let Some(&orig_tag) = vert_map.get(&ve.source) {
            ve.source = orig_tag;
        }
    }
}
