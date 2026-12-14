//! Sheet-metal solid assembly and flush seam sewing.

use std::collections::BTreeMap;

use cadr::brep::{
    BrepError, BrepModel, Curve, Curve2d, DEFAULT_EXACT_TOL, EdgeId, EvolutionHistory, FaceId,
    LocalRole, OriginFeature, SewConfig, ShellId, Surface, Vertex, VertexId, sew_faces,
};

use crate::error::FeatureError;

use super::helpers::{cross3, dot3, neg3, norm3, normalize3, sub3};
use super::solid::KernelSolid;

/// One perimeter segment of a stationary sheet-metal base core in 2D XY coordinates.
pub(crate) struct SheetBaseEdgeSeg {
    pub(crate) p0: [f64; 2],
    pub(crate) p1: [f64; 2],
    pub(crate) covered_by_flange: bool,
}

/// One bent flange extrusion paired with its origin and closing root side-face index.
pub(crate) struct SheetFlangePatch {
    pub(crate) solid: KernelSolid,
    pub(crate) origin: OriginFeature,
    pub(crate) history: EvolutionHistory,
    pub(crate) root_side_index: u32,
}

/// Assembles a watertight manifold multi-flange sheet-metal solid by combining planar base caps,
/// uncovered perimeter side walls, and open bent flange strips (omitting each flange's internal
/// root wall) via exact topological face sewing (`sew_faces`).
pub(crate) fn kernel_assemble_sheet_metal_solid(
    thickness_mm: f64,
    perimeter: &[SheetBaseEdgeSeg],
    flanges: &[SheetFlangePatch],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if !thickness_mm.is_finite() || thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet thickness_mm must be finite and positive, got {thickness_mm}"
        )));
    }
    let n = perimeter.len();
    if n < 3 {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet base perimeter requires at least 3 segments, got {n}"
        )));
    }

    let mut signed_area = 0.0_f64;
    for (idx, seg) in perimeter.iter().enumerate() {
        if !seg.p0[0].is_finite()
            || !seg.p0[1].is_finite()
            || !seg.p1[0].is_finite()
            || !seg.p1[1].is_finite()
        {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segment {idx} contains non-finite coordinates"
            )));
        }
        let next = &perimeter[(idx + 1) % n];
        let seg_len = (seg.p1[0] - seg.p0[0]).hypot(seg.p1[1] - seg.p0[1]);
        if seg_len <= 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segment {idx} has degenerate length {seg_len}"
            )));
        }
        let gap = (seg.p1[0] - next.p0[0]).hypot(seg.p1[1] - next.p0[1]);
        if gap > 1e-6 {
            return Err(FeatureError::InvalidParameter(format!(
                "base perimeter segments {idx} and {} are disconnected by {gap}",
                (idx + 1) % n
            )));
        }
        signed_area += 0.5 * (seg.p0[0] * seg.p1[1] - seg.p0[1] * seg.p1[0]);
    }
    if signed_area <= 1e-9 {
        return Err(FeatureError::InvalidParameter(format!(
            "base perimeter must be counter-clockwise with positive area, got {signed_area}"
        )));
    }

    let mut model = BrepModel::new();
    let (temp_solid, temp_shell) = model.create_solid_shell();
    let mut sew_list = Vec::new();

    let mut bot_verts = Vec::with_capacity(n);
    let mut top_verts = Vec::with_capacity(n);
    for seg in perimeter {
        bot_verts.push(model.add_vertex([seg.p0[0], seg.p0[1], 0.0])?);
        top_verts.push(model.add_vertex([seg.p0[0], seg.p0[1], thickness_mm])?);
    }

    let mut bot_edges = Vec::with_capacity(n);
    let mut top_edges = Vec::with_capacity(n);
    for (idx, (vb0, vt0)) in bot_verts.iter().zip(top_verts.iter()).enumerate() {
        let next = (idx + 1) % n;
        let vb1 = bot_verts[next];
        let vt1 = top_verts[next];
        let pb0 = vpt(&model, *vb0)?;
        let pb1 = vpt(&model, vb1)?;
        let pt0 = vpt(&model, *vt0)?;
        let pt1 = vpt(&model, vt1)?;
        let d_bot = sub3(pb1, pb0);
        let d_top = sub3(pt1, pt0);
        bot_edges.push(model.add_edge(*vb0, vb1, Curve::line(pb0, d_bot)?, (0.0, norm3(d_bot))));
        top_edges.push(model.add_edge(*vt0, vt1, Curve::line(pt0, d_top)?, (0.0, norm3(d_top))));
    }

    let mut vert_edges: Vec<Option<EdgeId>> = vec![None; n];
    for (idx, seg) in perimeter.iter().enumerate() {
        if seg.covered_by_flange {
            continue;
        }
        for corner in [idx, (idx + 1) % n] {
            if vert_edges[corner].is_none() {
                let pb = vpt(&model, bot_verts[corner])?;
                let eid = model.add_edge(
                    bot_verts[corner],
                    top_verts[corner],
                    Curve::line(pb, [0.0, 0.0, 1.0])?,
                    (0.0, thickness_mm),
                );
                vert_edges[corner] = Some(eid);
            }
        }
    }

    let p_ref = perimeter[0].p0;
    let bot_surf =
        Surface::plane_with_u([p_ref[0], p_ref[1], 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])?;
    let bot_loop: Vec<(EdgeId, bool, Option<Curve2d>)> = bot_edges
        .iter()
        .rev()
        .map(|&eid| (eid, false, None))
        .collect();
    sew_list.push(model.add_face_with_loops(temp_shell, bot_surf, true, &bot_loop, &[])?);

    let top_surf = Surface::plane_with_u(
        [p_ref[0], p_ref[1], thickness_mm],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    )?;
    let top_loop: Vec<(EdgeId, bool, Option<Curve2d>)> =
        top_edges.iter().map(|&eid| (eid, true, None)).collect();
    sew_list.push(model.add_face_with_loops(temp_shell, top_surf, true, &top_loop, &[])?);

    for (idx, seg) in perimeter.iter().enumerate() {
        if seg.covered_by_flange {
            continue;
        }
        let next = (idx + 1) % n;
        let pb0 = vpt(&model, bot_verts[idx])?;
        let pb1 = vpt(&model, bot_verts[next])?;
        let d = sub3(pb1, pb0);
        let side_surf = Surface::plane_with_u(pb0, cross3(d, [0.0, 0.0, 1.0]), d)?;
        let ev0 = vert_edges[idx].ok_or_else(|| {
            FeatureError::NonManifold("missing start vertical edge on free base wall".to_string())
        })?;
        let ev1 = vert_edges[next].ok_or_else(|| {
            FeatureError::NonManifold("missing end vertical edge on free base wall".to_string())
        })?;
        let wall_fid = model.add_face_with_loops(
            temp_shell,
            side_surf,
            true,
            &[
                (bot_edges[idx], true, None),
                (ev1, true, None),
                (top_edges[idx], false, None),
                (ev0, false, None),
            ],
            &[],
        )?;
        sew_list.push(wall_fid);
    }

    for patch in flanges {
        copy_flange_faces_without_root(patch, &mut model, temp_shell, &mut sew_list)?;
    }

    let max_tol = (0.1 * thickness_mm).clamp(1e-6, 1e-4);
    let sew_cfg = SewConfig {
        max_tolerance: max_tol,
        min_tolerance: DEFAULT_EXACT_TOL,
        allow_flip_normals: true,
        split_t_junctions: true,
        sample_count: 17,
        origin_feature: Some(origin),
    };
    let sew_rep = sew_faces(&mut model, &sew_list, &sew_cfg)?;
    model.shells.remove(temp_shell);
    model.solids.remove(temp_solid);

    let [solid_id] = sew_rep.solids.as_slice() else {
        return Err(FeatureError::NonManifold(format!(
            "sheet-metal sewing expected 1 closed solid, got {} solids, {} open shells, {} free edges, {} non-manifold edges",
            sew_rep.solids.len(),
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    };
    if !sew_rep.open_shells.is_empty()
        || !sew_rep.free_edges.is_empty()
        || !sew_rep.non_manifold_edges.is_empty()
    {
        return Err(FeatureError::NonManifold(format!(
            "sheet-metal sewing left open/non-manifold boundaries (open_shells={}, free_edges={}, non_manifold_edges={})",
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    }

    let ks = KernelSolid::new(model, *solid_id)?;
    ks.validate()?;
    Ok((ks, sew_rep.history))
}

fn copy_solid_faces_excluding_seam(
    solid: &KernelSolid,
    seam_origin: [f64; 3],
    seam_normal: [f64; 3],
    dst: &mut BrepModel,
    temp_shell: ShellId,
    sew_list: &mut Vec<FaceId>,
) -> Result<usize, FeatureError> {
    solid.validate()?;
    let src = &solid.model;
    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let mut skipped = 0usize;

    for old_fid in solid.face_ids() {
        if let Ok((f_orig, f_norm)) = solid.face_plane_info(old_fid)
            && dot3(f_norm, seam_normal) > 1.0 - 1e-5
            && dot3(sub3(f_orig, seam_origin), seam_normal).abs() <= 1e-5
        {
            skipped += 1;
            continue;
        }
        let old_face = src
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        let copy_loop = |lid,
                         dst: &mut BrepModel,
                         v_map: &mut BTreeMap<VertexId, VertexId>,
                         e_map: &mut BTreeMap<EdgeId, EdgeId>|
         -> Result<Vec<(EdgeId, bool, Option<Curve2d>)>, FeatureError> {
            let ces = src.loop_coedges(lid)?;
            let mut mapped = Vec::with_capacity(ces.len());
            for ce_id in ces {
                let ce = src.coedges.get(ce_id).ok_or_else(|| {
                    BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}"))
                })?;
                let new_eid = intern_patch_edge(src, dst, v_map, e_map, ce.edge)?;
                mapped.push((new_eid, ce.sense, ce.pcurve.clone()));
            }
            Ok(mapped)
        };
        let mapped_outer = copy_loop(old_face.outer_loop, dst, &mut v_map, &mut e_map)?;
        let mut mapped_inners = Vec::with_capacity(old_face.inner_loops.len());
        for &in_lid in &old_face.inner_loops {
            mapped_inners.push(copy_loop(in_lid, dst, &mut v_map, &mut e_map)?);
        }
        let new_fid = dst.add_face_with_loops(
            temp_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &mapped_inners,
        )?;
        sew_list.push(new_fid);
    }
    Ok(skipped)
}

/// Joins two manifold solids meeting flush across a shared planar seam `(seam_origin, seam_normal)`
/// where `solid_a` has outward normal `-seam_normal` and `solid_b` has outward normal `+seam_normal`.
pub(crate) fn kernel_sew_flush_solids(
    solid_a: &KernelSolid,
    solid_b: &KernelSolid,
    seam_origin: [f64; 3],
    seam_normal: [f64; 3],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let n_hat = normalize3(seam_normal, "flush seam normal")?;
    let neg_n = neg3(n_hat);
    let mut model = BrepModel::new();
    let (temp_solid, temp_shell) = model.create_solid_shell();
    let mut sew_list = Vec::new();

    let skipped_a = copy_solid_faces_excluding_seam(
        solid_a,
        seam_origin,
        neg_n,
        &mut model,
        temp_shell,
        &mut sew_list,
    )?;
    let skipped_b = copy_solid_faces_excluding_seam(
        solid_b,
        seam_origin,
        n_hat,
        &mut model,
        temp_shell,
        &mut sew_list,
    )?;
    if skipped_a == 0 || skipped_b == 0 {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing expected seam faces on both halves (skipped_a={skipped_a}, skipped_b={skipped_b})"
        )));
    }

    let sew_cfg = SewConfig {
        max_tolerance: 1e-4,
        min_tolerance: DEFAULT_EXACT_TOL,
        allow_flip_normals: true,
        split_t_junctions: true,
        sample_count: 17,
        origin_feature: Some(origin),
    };
    let sew_rep = sew_faces(&mut model, &sew_list, &sew_cfg)?;
    model.shells.remove(temp_shell);
    model.solids.remove(temp_solid);

    let [solid_id] = sew_rep.solids.as_slice() else {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing expected 1 closed solid, got {} solids, {} open shells, {} free edges, {} non-manifold edges",
            sew_rep.solids.len(),
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    };
    if !sew_rep.open_shells.is_empty()
        || !sew_rep.free_edges.is_empty()
        || !sew_rep.non_manifold_edges.is_empty()
    {
        return Err(FeatureError::NonManifold(format!(
            "flush seam sewing left open/non-manifold boundaries (open_shells={}, free_edges={}, non-manifold={})",
            sew_rep.open_shells.len(),
            sew_rep.free_edges.len(),
            sew_rep.non_manifold_edges.len(),
        )));
    }
    let ks = KernelSolid::new(model, *solid_id)?;
    ks.validate()?;
    Ok((ks, sew_rep.history))
}

pub(super) fn vpt(model: &BrepModel, id: VertexId) -> Result<[f64; 3], BrepError> {
    model
        .vertices
        .get(id)
        .map(|v| v.point)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {id:?}")))
}

fn copy_flange_faces_without_root(
    patch: &SheetFlangePatch,
    dst: &mut BrepModel,
    temp_shell: ShellId,
    sew_list: &mut Vec<FaceId>,
) -> Result<(), FeatureError> {
    patch.solid.validate()?;
    let root_fid = patch
        .solid
        .find_face_by_origin_role(
            &patch.history,
            patch.origin,
            LocalRole::Side {
                index: patch.root_side_index,
            },
        )
        .ok_or_else(|| {
            FeatureError::NonManifold(format!(
                "missing closing root face Side({}) on sheet-metal flange",
                patch.root_side_index
            ))
        })?;

    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();
    let src = &patch.solid.model;

    for old_fid in patch.solid.face_ids() {
        if old_fid == root_fid {
            continue;
        }
        let old_face = src
            .faces
            .get(old_fid)
            .ok_or_else(|| BrepError::InvalidEntityId(format!("missing face {old_fid:?}")))?;
        if !old_face.inner_loops.is_empty() {
            return Err(FeatureError::NonManifold(
                "flange patch face unexpectedly contains inner hole loops".to_string(),
            ));
        }
        let outer_ces = src.loop_coedges(old_face.outer_loop)?;
        let mut mapped_outer = Vec::with_capacity(outer_ces.len());
        for ce_id in outer_ces {
            let ce = src
                .coedges
                .get(ce_id)
                .ok_or_else(|| BrepError::InvalidEntityId(format!("missing coedge {ce_id:?}")))?;
            let new_eid = intern_patch_edge(src, dst, &mut v_map, &mut e_map, ce.edge)?;
            mapped_outer.push((new_eid, ce.sense, ce.pcurve.clone()));
        }
        let new_fid = dst.add_face_with_loops(
            temp_shell,
            old_face.surface.clone(),
            old_face.sense,
            &mapped_outer,
            &[],
        )?;
        sew_list.push(new_fid);
    }

    Ok(())
}

fn intern_patch_vertex(
    src: &BrepModel,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    old_vid: VertexId,
) -> Result<VertexId, FeatureError> {
    if let Some(&mapped) = v_map.get(&old_vid) {
        return Ok(mapped);
    }
    let old_v = src
        .vertices
        .get(old_vid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing vertex {old_vid:?}")))?;
    let new_vid = dst.vertices.insert(Vertex {
        point: old_v.point,
        exact: old_v.exact.clone(),
    });
    v_map.insert(old_vid, new_vid);
    Ok(new_vid)
}

pub(super) fn intern_patch_edge(
    src: &BrepModel,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
    old_eid: EdgeId,
) -> Result<EdgeId, FeatureError> {
    if let Some(&mapped) = e_map.get(&old_eid) {
        return Ok(mapped);
    }
    let old_e = src
        .edges
        .get(old_eid)
        .ok_or_else(|| BrepError::InvalidEntityId(format!("missing edge {old_eid:?}")))?;
    let new_start = intern_patch_vertex(src, dst, v_map, old_e.start)?;
    let new_end = intern_patch_vertex(src, dst, v_map, old_e.end)?;
    let new_eid = dst.add_edge(new_start, new_end, old_e.curve.clone(), old_e.t_range);
    e_map.insert(old_eid, new_eid);
    Ok(new_eid)
}
