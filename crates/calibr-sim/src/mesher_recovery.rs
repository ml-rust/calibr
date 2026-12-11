//! Mesh recovery, sliver removal, and face recovery helpers for Delaunay 3D meshing.

use std::collections::BTreeSet;

use cadr::brep::FaceId;
use cadr::predicates::Orientation;

use super::{
    fea_orient, make_positive_tet, sorted_edge_key, sorted_tri_key, tet_det4,
    tet_min_scaled_jacobian,
};
use crate::error::{SimError, add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

pub(crate) struct CollinearCapSeed {
    pub(crate) ti: usize,
    pub(crate) si1: usize,
    pub(crate) si2: usize,
    pub(crate) fid: FaceId,
    pub(crate) m: usize,
    pub(crate) x: usize,
    pub(crate) b: usize,
    pub(crate) d: usize,
    pub(crate) k_degen: usize,
    pub(crate) good_t1: [usize; 3],
    pub(crate) u_old1: [f64; 3],
    pub(crate) u_good1: [f64; 3],
}

pub(crate) fn unit_tri_normal(pts: &[[f64; 3]], tri: [usize; 3]) -> Option<[f64; 3]> {
    let n = cross3(
        sub3(pts[tri[1]], pts[tri[0]]),
        sub3(pts[tri[2]], pts[tri[0]]),
    );
    let len = norm3(n);
    if !len.is_finite() || len <= 1e-15 {
        return None;
    }
    Some(scale3(n, len.recip()))
}

#[inline]
pub(crate) fn tet_sj_for_verts(pts: &[[f64; 3]], v: [usize; 4]) -> f64 {
    tet_min_scaled_jacobian([pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]])
}

pub(crate) fn is_sliver_verts(pts: &[[f64; 3]], v: [usize; 4]) -> bool {
    const SLIVER_SJ_THRESH: f64 = 1e-4;
    const SLIVER_DET_RATIO_THRESH: f64 = 1e-6;
    let c = [pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]];
    let det4 = tet_det4(c[0], c[1], c[2], c[3]);
    if !det4.is_finite() || det4 <= 0.0 {
        return true;
    }
    let sj = tet_min_scaled_jacobian(c);
    if !sj.is_finite() || sj < SLIVER_SJ_THRESH {
        return true;
    }
    let mut max_e_sq = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            max_e_sq = max_e_sq.max(norm_sq3(sub3(c[j], c[i])));
        }
    }
    let max_e = max_e_sq.sqrt();
    if max_e <= 1e-15 {
        return true;
    }
    det4 / (max_e * max_e * max_e) < SLIVER_DET_RATIO_THRESH
}

pub(crate) type ImprovedFlipTets<const N: usize> = ([[usize; 4]; N], f64);

pub(crate) fn flip_improves_min_sj<const N: usize>(
    pts: &[[f64; 3]],
    old_min_sj: f64,
    cands: [[usize; 4]; N],
) -> Result<Option<ImprovedFlipTets<N>>, SimError> {
    let mut out = [[0usize; 4]; N];
    let mut new_min_sj = f64::INFINITY;
    for (slot, cand) in out.iter_mut().zip(cands) {
        let Some(pos_v) = make_positive_tet(pts, cand)? else {
            return Ok(None);
        };
        let det4 = tet_det4(pts[pos_v[0]], pts[pos_v[1]], pts[pos_v[2]], pts[pos_v[3]]);
        if !det4.is_finite() || det4 <= 0.0 {
            return Ok(None);
        }
        let sj = tet_sj_for_verts(pts, pos_v);
        if !sj.is_finite() {
            return Ok(None);
        }
        new_min_sj = new_min_sj.min(sj);
        *slot = pos_v;
    }
    let threshold = if old_min_sj > 0.0 {
        old_min_sj * 1.05 + 1e-9
    } else {
        1e-9
    };
    if new_min_sj > threshold {
        Ok(Some((out, new_min_sj)))
    } else {
        Ok(None)
    }
}

pub(crate) fn valid_44_diagonal_cands(
    pts: &[[f64; 3]],
    u: usize,
    v: usize,
    ring: [usize; 4],
) -> Result<Option<[[usize; 4]; 4]>, SimError> {
    let [r0, r1, r2, r3] = ring;
    let o_12_u = fea_orient(pts[r0], pts[r1], pts[r2], pts[u])?;
    let o_12_v = fea_orient(pts[r0], pts[r1], pts[r2], pts[v])?;
    let o_23_u = fea_orient(pts[r0], pts[r2], pts[r3], pts[u])?;
    let o_23_v = fea_orient(pts[r0], pts[r2], pts[r3], pts[v])?;
    if o_12_u == Orientation::Zero
        || o_12_v == Orientation::Zero
        || o_12_u == o_12_v
        || o_23_u != o_12_u
        || o_23_v != o_12_v
    {
        return Ok(None);
    }
    let o_u_1 = fea_orient(pts[r0], pts[r2], pts[u], pts[r1])?;
    let o_u_3 = fea_orient(pts[r0], pts[r2], pts[u], pts[r3])?;
    let o_v_1 = fea_orient(pts[r0], pts[r2], pts[v], pts[r1])?;
    let o_v_3 = fea_orient(pts[r0], pts[r2], pts[v], pts[r3])?;
    if o_u_1 == Orientation::Zero
        || o_u_3 == Orientation::Zero
        || o_u_1 == o_u_3
        || o_v_1 == Orientation::Zero
        || o_v_3 == Orientation::Zero
        || o_v_1 == o_v_3
    {
        return Ok(None);
    }
    Ok(Some([
        [r0, r2, r1, u],
        [r0, r2, r1, v],
        [r0, r2, r3, u],
        [r0, r2, r3, v],
    ]))
}

pub(crate) fn tet_opposite_face_oriented(v: [usize; 4], k: usize) -> [usize; 3] {
    match k {
        0 => [v[1], v[2], v[3]],
        1 => [v[0], v[3], v[2]],
        2 => [v[0], v[1], v[3]],
        _ => [v[0], v[2], v[1]],
    }
}

pub(crate) fn tet_opposite_face_key(v: [usize; 4], k: usize) -> [usize; 3] {
    let f = tet_opposite_face_oriented(v, k);
    sorted_tri_key(f[0], f[1], f[2])
}

pub(crate) fn positive_flip_tets<const N: usize>(
    pts: &[[f64; 3]],
    cands: [[usize; 4]; N],
) -> Result<Option<[[usize; 4]; N]>, SimError> {
    const MIN_FLIP_TET_DET4: f64 = 1e-10;
    let mut out = [[0usize; 4]; N];
    for (slot, cand) in out.iter_mut().zip(cands) {
        let Some(pos_v) = make_positive_tet(pts, cand)? else {
            return Ok(None);
        };
        let det4 = tet_det4(pts[pos_v[0]], pts[pos_v[1]], pts[pos_v[2]], pts[pos_v[3]]);
        if !det4.is_finite() || det4 <= MIN_FLIP_TET_DET4 {
            return Ok(None);
        }
        *slot = pos_v;
    }
    Ok(Some(out))
}

pub(crate) fn directed_edge_and_opp(
    tri: [usize; 3],
    a: usize,
    b: usize,
) -> Option<(usize, usize, usize)> {
    for i in 0..3 {
        let u = tri[i];
        let v = tri[(i + 1) % 3];
        let w = tri[(i + 2) % 3];
        if sorted_edge_key(u, v) == sorted_edge_key(a, b) {
            return Some((u, v, w));
        }
    }
    None
}

pub(crate) fn push_quad_split(
    pts: &[[f64; 3]],
    out: &mut Vec<([usize; 3], FaceId)>,
    tri: [usize; 3],
    mab: usize,
    mca: usize,
    fid: FaceId,
) {
    let [a, b, c] = tri;
    out.push(([a, mab, mca], fid));
    let d1_sq = norm_sq3(sub3(pts[c], pts[mab]));
    let d2_sq = norm_sq3(sub3(pts[mca], pts[b]));
    if d1_sq <= d2_sq {
        out.push(([mab, b, c], fid));
        out.push(([mab, c, mca], fid));
    } else {
        out.push(([mab, b, mca], fid));
        out.push(([b, c, mca], fid));
    }
}

pub(crate) fn tri_edges_by_desc_len_sq(
    pts: &[[f64; 3]],
    tri: [usize; 3],
) -> [(usize, usize, f64); 3] {
    let mut edges = [
        (tri[0], tri[1], 0.0),
        (tri[1], tri[2], 0.0),
        (tri[2], tri[0], 0.0),
    ];
    for slot in &mut edges {
        let (u, v) = sorted_edge_key(slot.0, slot.1);
        slot.0 = u;
        slot.1 = v;
        slot.2 = norm_sq3(sub3(pts[v], pts[u]));
    }
    edges.sort_by(|lhs, rhs| {
        rhs.2
            .total_cmp(&lhs.2)
            .then_with(|| lhs.0.cmp(&rhs.0))
            .then_with(|| lhs.1.cmp(&rhs.1))
    });
    edges
}

pub(crate) fn trace_missing_tri(
    pts: &[[f64; 3]],
    surf_tri: ([usize; 3], FaceId),
    tet_edges: &BTreeSet<(usize, usize)>,
    pierce: Option<[f64; 3]>,
    insert_ok: bool,
    note: &str,
) {
    let (tri, fid) = surf_tri;
    let len0 = norm3(sub3(pts[tri[1]], pts[tri[0]]));
    let len1 = norm3(sub3(pts[tri[2]], pts[tri[1]]));
    let len2 = norm3(sub3(pts[tri[0]], pts[tri[2]]));
    let edges_in_tets = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
        .iter()
        .filter(|&&(u, v)| tet_edges.contains(&sorted_edge_key(u, v)))
        .count();
    let pierce_tag = if pierce.is_some() { "Some" } else { "None" };
    eprintln!(
        "[mesher] missing tri={tri:?} fid={fid:?} lens=[{len0:.4},{len1:.4},{len2:.4}] \
         edges_in_tets={edges_in_tets}/3 pierce={pierce_tag} insert_ok={insert_ok} ({note})"
    );
}

pub(crate) fn interior_point_in_tri(
    p: [f64; 3],
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    n: [f64; 3],
    n_sq: f64,
) -> bool {
    if norm3(sub3(p, pa)) <= 1e-4 || norm3(sub3(p, pb)) <= 1e-4 || norm3(sub3(p, pc)) <= 1e-4 {
        return false;
    }
    let wc = dot3(cross3(sub3(pb, pa), sub3(p, pa)), n) / n_sq;
    let wa = dot3(cross3(sub3(pc, pb), sub3(p, pb)), n) / n_sq;
    let wb = dot3(cross3(sub3(pa, pc), sub3(p, pc)), n) / n_sq;
    wa > 1e-5 && wb > 1e-5 && wc > 1e-5
}

pub(crate) fn clip_coplanar_segment_to_tri(
    pu: [f64; 3],
    pv: [f64; 3],
    pa: [f64; 3],
    pb: [f64; 3],
    pc: [f64; 3],
    n: [f64; 3],
) -> Option<[f64; 3]> {
    let n_sq = norm_sq3(n);
    if !n_sq.is_finite() || n_sq <= 1e-24 {
        return None;
    }
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    for (v0, v1) in [(pa, pb), (pb, pc), (pc, pa)] {
        let edge = sub3(v1, v0);
        let alpha = dot3(cross3(edge, sub3(pu, v0)), n);
        let beta = dot3(cross3(edge, sub3(pv, v0)), n);
        if alpha <= 0.0 && beta <= 0.0 {
            return None;
        }
        let d = beta - alpha;
        if d > 0.0 && alpha < 0.0 {
            t_lo = t_lo.max(-alpha / d);
        } else if d < 0.0 && beta < 0.0 {
            t_hi = t_hi.min(-alpha / d);
        }
        if t_hi <= t_lo + 1e-4 {
            return None;
        }
    }
    let t_mid = 0.5 * (t_lo + t_hi);
    if !t_mid.is_finite() || t_mid <= 1e-4 || t_mid >= 1.0 - 1e-4 {
        return None;
    }
    let p_hit = add3(pu, scale3(sub3(pv, pu), t_mid));
    interior_point_in_tri(p_hit, pa, pb, pc, n, n_sq).then_some(p_hit)
}

#[inline]
pub(crate) fn edge_overlaps_aabb(
    pu: [f64; 3],
    pv: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> bool {
    for d in 0..3 {
        let emin = pu[d].min(pv[d]);
        let emax = pu[d].max(pv[d]);
        if emax < bmin[d] || emin > bmax[d] {
            return false;
        }
    }
    true
}

pub(crate) fn tri_padded_aabb(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let tmin = [
        pa[0].min(pb[0]).min(pc[0]),
        pa[1].min(pb[1]).min(pc[1]),
        pa[2].min(pb[2]).min(pc[2]),
    ];
    let tmax = [
        pa[0].max(pb[0]).max(pc[0]),
        pa[1].max(pb[1]).max(pc[1]),
        pa[2].max(pb[2]).max(pc[2]),
    ];
    let span = (tmax[0] - tmin[0])
        .max(tmax[1] - tmin[1])
        .max(tmax[2] - tmin[2])
        .max(1.0);
    let pad = 1e-6 * span;
    (
        [tmin[0] - pad, tmin[1] - pad, tmin[2] - pad],
        [tmax[0] + pad, tmax[1] + pad, tmax[2] + pad],
    )
}

pub(crate) fn segment_crosses_triangle(
    u: [f64; 3],
    v: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> Result<bool, SimError> {
    let ou = fea_orient(a, b, c, u)?;
    let ov = fea_orient(a, b, c, v)?;
    if ou == Orientation::Zero || ov == Orientation::Zero || ou == ov {
        return Ok(false);
    }
    let o1 = fea_orient(a, b, u, v)?;
    let o2 = fea_orient(b, c, u, v)?;
    let o3 = fea_orient(c, a, u, v)?;
    Ok(o1 == o2 && o2 == o3 && o1 != Orientation::Zero)
}

/// Returns `true` when boundary face recovery is genuinely diverging.
///
/// Conforming edge splits on a small local cluster (`<= 32` missing faces)
/// legitimately increase `cur_missing` across several consecutive rounds when
/// splitting shared edges with already-recovered neighbors. True blow-up grows
/// unboundedly past 32 unrecovered faces across many consecutive growth rounds;
/// `max_rounds` and `max_pts` still bound termination in all cases.
pub(crate) fn should_abort_face_recovery_divergence(
    growing_split_rounds: usize,
    cur_missing: usize,
) -> bool {
    growing_split_rounds >= 8 && cur_missing > 32
}

pub(crate) fn is_face_locked(
    fk: [usize; 3],
    locked_faces: Option<&BTreeSet<[usize; 3]>>,
    exempt_edge: Option<(usize, usize)>,
) -> bool {
    let Some(lf) = locked_faces else {
        return false;
    };
    if !lf.contains(&fk) {
        return false;
    }
    if let Some((u, v)) = exempt_edge
        && fk.contains(&u)
        && fk.contains(&v)
    {
        return false;
    }
    true
}

pub(crate) fn is_obtuse_tri_edges(edges: [(usize, usize, f64); 3]) -> bool {
    edges[0].2 > edges[1].2 + edges[2].2
}
