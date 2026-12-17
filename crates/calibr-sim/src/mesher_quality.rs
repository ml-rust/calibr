//! SOTA tetrahedral mesh quality optimization: generalized boundary-preserving flat-cap
//! elimination (coplanar 2-2 boundary quad swaps and interior-lifted Steiner splits),
//! Klincsek-DP `n-m` (`n = 3..=7`) edge removal, and ODT/Laplacian + active-set `min_sj`
//! vertex smoothing.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, TriangleBvh};
use cadr::predicates::Orientation;

use super::recovery::{
    CollinearCapSeed, directed_edge_and_opp, flip_improves_min_sj, is_sliver_verts,
    tet_opposite_face_key, tet_opposite_face_oriented, tet_sj_for_verts, tri_edges_by_desc_len_sq,
    unit_tri_normal,
};
use super::{
    Delaunay3d, fea_orient, make_positive_tet, sorted_edge_key, sorted_tri_key, tet_det4,
    tet_min_scaled_jacobian, third_vertex, winding_number,
};
use crate::error::{SimError, add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};

pub(crate) const MM_TO_M: f64 = 1e-3;
const FLAT_CAP_SJ_THRESH: f64 = 1e-4;
const MIN_FEA_VOL_M3: f64 = 1e-18;
const KLINCSEK_SJ_THRESH: f64 = 0.05;
const SMOOTH_SJ_THRESH: f64 = 0.15;
const MAX_KLINCSEK_RING: usize = 7;

#[inline]
pub(crate) fn tet_vol_m3(pts: &[[f64; 3]], v: [usize; 4]) -> f64 {
    let p0 = scale3(pts[v[0]], MM_TO_M);
    let p1 = scale3(pts[v[1]], MM_TO_M);
    let p2 = scale3(pts[v[2]], MM_TO_M);
    let p3 = scale3(pts[v[3]], MM_TO_M);
    tet_det4(p0, p1, p2, p3) / 6.0
}

#[inline]
fn is_flat_cap_or_degenerate(pts: &[[f64; 3]], v: [usize; 4]) -> bool {
    let vol_m3 = tet_vol_m3(pts, v);
    if !vol_m3.is_finite() || vol_m3 <= MIN_FEA_VOL_M3 {
        return true;
    }
    let sj = tet_sj_for_verts(pts, v);
    if !sj.is_finite() || sj < FLAT_CAP_SJ_THRESH {
        return true;
    }
    is_sliver_verts(pts, v)
}

#[inline]
fn is_fea_positive_tet(pts: &[[f64; 3]], v: [usize; 4]) -> Result<Option<[usize; 4]>, SimError> {
    let Some(pos_v) = make_positive_tet(pts, v)? else {
        return Ok(None);
    };
    let det4 = tet_det4(pts[pos_v[0]], pts[pos_v[1]], pts[pos_v[2]], pts[pos_v[3]]);
    if !det4.is_finite() || det4 <= 0.0 {
        return Ok(None);
    }
    let vol_m3 = tet_vol_m3(pts, pos_v);
    if !vol_m3.is_finite() || vol_m3 <= 0.0 {
        return Ok(None);
    }
    let sj = tet_sj_for_verts(pts, pos_v);
    if !sj.is_finite() || sj <= 0.0 {
        return Ok(None);
    }
    Ok(Some(pos_v))
}

struct QualityTopology {
    boundary_face_map: BTreeMap<[usize; 3], usize>,
    locked_faces: BTreeSet<[usize; 3]>,
    surf_edges: BTreeSet<(usize, usize)>,
    brep_edge_segs: BTreeSet<(usize, usize)>,
    surf_edge_to_tris: BTreeMap<(usize, usize), Vec<usize>>,
}

impl QualityTopology {
    fn build(del: &Delaunay3d) -> Self {
        let mut boundary_face_map = BTreeMap::new();
        let mut locked_faces = BTreeSet::new();
        let mut surf_edges = BTreeSet::new();
        let mut surf_edge_to_tris: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

        for (si, &(tri, _)) in del.surf_tris.iter().enumerate() {
            let fk = sorted_tri_key(tri[0], tri[1], tri[2]);
            boundary_face_map.insert(fk, si);
            locked_faces.insert(fk);
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let ek = sorted_edge_key(a, b);
                surf_edges.insert(ek);
                surf_edge_to_tris.entry(ek).or_default().push(si);
            }
        }

        let mut brep_edge_segs = BTreeSet::new();
        for chain in del.edge_chains.values() {
            for w in chain.windows(2) {
                brep_edge_segs.insert(sorted_edge_key(w[0], w[1]));
            }
        }

        Self {
            boundary_face_map,
            locked_faces,
            surf_edges,
            brep_edge_segs,
            surf_edge_to_tris,
        }
    }
}

fn build_surface_bvh(del: &Delaunay3d) -> (TriangleBvh, f64) {
    let raw_tris: Vec<[usize; 3]> = del.surf_tris.iter().map(|&(tri, _)| tri).collect();
    let bvh = TriangleBvh::from_mesh(&del.pts, &raw_tris);
    let diag = bvh.root_aabb().map_or(100.0, |aabb| {
        let d = sub3(aabb.max, aabb.min);
        norm3(d).max(1.0)
    });
    (bvh, diag)
}

impl Delaunay3d {
    /// Runs generalized boundary-preserving flat-cap removal, Klincsek-DP `n-m` edge removal,
    /// and smart ODT/active-set interior vertex smoothing.
    pub(crate) fn optimize_mesh_quality(
        &mut self,
        _model: &BrepModel,
        trace: bool,
    ) -> Result<(), SimError> {
        const MAX_OUTER_PASSES: usize = 4;
        const MAX_EXTRA_CAPS_PER_PASS: usize = 512;

        #[cfg(not(target_arch = "wasm32"))]
        let t_start = trace.then(std::time::Instant::now);

        let mut is_interior = self.classify_interior_tets();
        let (mut bvh, mut box_diag) = build_surface_bvh(self);
        let mut bvh_dirty = false;

        for pass in 0..MAX_OUTER_PASSES {
            if bvh_dirty {
                (bvh, box_diag) = build_surface_bvh(self);
                bvh_dirty = false;
            }
            let mut topo = QualityTopology::build(self);

            let flat_caps: Vec<usize> = (0..self.tets.len().min(is_interior.len()))
                .filter(|&ti| {
                    is_interior[ti]
                        && self.is_valid_mesh_tet(ti)
                        && is_flat_cap_or_degenerate(&self.pts, self.tets[ti].v)
                })
                .collect();

            let mut fixed_caps = 0usize;
            for &ti in &flat_caps {
                if fixed_caps >= MAX_EXTRA_CAPS_PER_PASS {
                    break;
                }
                if !self.is_valid_mesh_tet(ti)
                    || !is_interior[ti]
                    || !is_flat_cap_or_degenerate(&self.pts, self.tets[ti].v)
                {
                    continue;
                }

                if self.try_coplanar_22_boundary_swap(ti, &mut topo, &mut is_interior)? {
                    fixed_caps += 1;
                    bvh_dirty = true;
                    continue;
                }

                if self.split_flat_cap_by_interior_lift(
                    ti,
                    &topo,
                    &bvh,
                    box_diag,
                    &mut is_interior,
                )? {
                    fixed_caps += 1;
                    continue;
                }

                if self.try_split_cap_boundary_edge(ti, &topo, &mut is_interior)? {
                    fixed_caps += 1;
                    bvh_dirty = true;
                    topo = QualityTopology::build(self);
                }
            }

            if bvh_dirty {
                topo = QualityTopology::build(self);
            }

            let klincsek_ops = self.run_klincsek_pass(&topo, &mut is_interior)?;

            let remaining_caps = (0..self.tets.len().min(is_interior.len()))
                .filter(|&ti| {
                    is_interior[ti]
                        && self.is_valid_mesh_tet(ti)
                        && is_flat_cap_or_degenerate(&self.pts, self.tets[ti].v)
                })
                .count();

            if trace {
                let min_sj = self.min_interior_sj_val(&is_interior);
                eprintln!(
                    "[mesher] quality pass={pass}: caps_fixed={fixed_caps}, \
                     klincsek={klincsek_ops}, remaining_caps={remaining_caps}, min_sj={min_sj:.3e}"
                );
            }

            if remaining_caps == 0 && klincsek_ops == 0 {
                break;
            }
            if fixed_caps == 0 && klincsek_ops == 0 {
                break;
            }
        }

        let _smooth_ops = self.smooth_interior_vertices(&is_interior)?;

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = t_start {
            let min_sj = self.min_interior_sj_val(&is_interior);
            let min_vol_m3 = self.min_interior_vol_m3(&is_interior);
            eprintln!(
                "[mesher] optimize_mesh_quality: min_sj={min_sj:.3e}, min_vol_m3={min_vol_m3:.3e} in {} ms",
                t.elapsed().as_millis()
            );
        }

        Ok(())
    }

    fn min_interior_sj_val(&self, is_interior: &[bool]) -> f64 {
        let mut m = f64::INFINITY;
        for (ti, &inside) in is_interior.iter().enumerate().take(self.tets.len()) {
            if inside && self.is_valid_mesh_tet(ti) {
                m = m.min(self.tet_sj(ti));
            }
        }
        if m.is_finite() { m } else { 0.0 }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn min_interior_vol_m3(&self, is_interior: &[bool]) -> f64 {
        let mut m = f64::INFINITY;
        for (ti, &inside) in is_interior.iter().enumerate().take(self.tets.len()) {
            if inside && self.is_valid_mesh_tet(ti) {
                m = m.min(tet_vol_m3(&self.pts, self.tets[ti].v));
            }
        }
        if m.is_finite() { m } else { 0.0 }
    }

    fn try_coplanar_22_boundary_swap(
        &mut self,
        ti: usize,
        topo: &mut QualityTopology,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v = self.tets[ti].v;
        let mut b_slots: [(usize, usize, [usize; 3]); 4] = [(0, 0, [0; 3]); 4];
        let mut b_len = 0usize;
        let mut i_slots: [usize; 4] = [0; 4];
        let mut i_len = 0usize;

        for k in 0..4 {
            let fk = tet_opposite_face_key(v, k);
            if let Some(&si) = topo.boundary_face_map.get(&fk) {
                b_slots[b_len] = (k, si, fk);
                b_len += 1;
            } else {
                i_slots[i_len] = k;
                i_len += 1;
            }
        }

        // Mode A: 1-tet coplanar boundary cap peel (`b_len == 2`, same `FaceId` or G1 tangent seam).
        if b_len == 2 && i_len == 2 {
            let (k1, si1, old_fk1) = b_slots[0];
            let (k2, si2, old_fk2) = b_slots[1];
            let (k3, k4) = (i_slots[0], i_slots[1]);
            let interior_nbrs_ok = [k3, k4].into_iter().all(|k_int| {
                self.tets[ti].nbr[k_int]
                    .is_some_and(|nb| self.is_valid_mesh_tet(nb) && is_interior[nb])
            });
            if si1 != si2 && interior_nbrs_ok {
                let (t1, fid1) = self.surf_tris[si1];
                let (t2, fid2) = self.surf_tris[si2];
                let b = v[k1];
                let d = v[k2];
                let a = v[k3];
                let c = v[k4];
                let shared_ek = sorted_edge_key(a, c);
                let new_diag = sorted_edge_key(b, d);
                let allow_cross_face = fid1 == fid2 || !topo.brep_edge_segs.contains(&shared_ek);

                if allow_cross_face
                    && !topo.surf_edges.contains(&new_diag)
                    && !topo.brep_edge_segs.contains(&new_diag)
                    && let (Some(u_old1), Some(u_old2)) = (
                        unit_tri_normal(&self.pts, t1),
                        unit_tri_normal(&self.pts, t2),
                    )
                {
                    let dot_old = dot3(u_old1, u_old2);
                    let same_face = fid1 == fid2;
                    let sj = self.tet_sj(ti);
                    let min_pair = if !same_face {
                        0.999
                    } else if sj < 1e-10 {
                        0.1
                    } else {
                        0.75
                    };
                    let min_new = if !same_face {
                        0.999
                    } else if sj < 1e-10 {
                        0.1
                    } else {
                        0.7
                    };
                    if dot_old > min_pair
                        && let Some((va, vc, opp_t1)) = directed_edge_and_opp(t1, a, c)
                        && opp_t1 == d
                        && third_vertex(t2, va, vc) == Some(b)
                    {
                        let new_t1 = [va, b, d];
                        let new_t2 = [b, vc, d];
                        match (
                            unit_tri_normal(&self.pts, new_t1),
                            unit_tri_normal(&self.pts, new_t2),
                        ) {
                            (Some(u_new1), Some(u_new2)) => {
                                if dot3(u_new1, u_old1) > min_new
                                    && dot3(u_new2, u_old1) > min_new
                                    && dot3(u_new1, u_new2) > min_pair
                                {
                                    let new_fk1 = sorted_tri_key(new_t1[0], new_t1[1], new_t1[2]);
                                    let new_fk2 = sorted_tri_key(new_t2[0], new_t2[1], new_t2[2]);
                                    if !topo.boundary_face_map.contains_key(&new_fk1)
                                        && !topo.boundary_face_map.contains_key(&new_fk2)
                                    {
                                        topo.boundary_face_map.remove(&old_fk1);
                                        topo.boundary_face_map.remove(&old_fk2);
                                        topo.boundary_face_map.insert(new_fk1, si1);
                                        topo.boundary_face_map.insert(new_fk2, si2);
                                        topo.locked_faces.remove(&old_fk1);
                                        topo.locked_faces.remove(&old_fk2);
                                        topo.locked_faces.insert(new_fk1);
                                        topo.locked_faces.insert(new_fk2);
                                        topo.surf_edges.remove(&sorted_edge_key(va, vc));
                                        topo.surf_edges.insert(new_diag);
                                        self.surf_tris[si1].0 = new_t1;
                                        self.surf_tris[si2].0 = new_t2;
                                        is_interior[ti] = false;
                                        *topo = QualityTopology::build(self);
                                        return Ok(true);
                                    }
                                }
                            }
                            (None, Some(u_good1)) if same_face => {
                                let k_degen = if vc == a { k3 } else { k4 };
                                let seed = CollinearCapSeed {
                                    ti,
                                    si1,
                                    si2,
                                    fid: fid1,
                                    m: va,
                                    x: vc,
                                    b,
                                    d,
                                    k_degen,
                                    good_t1: new_t2,
                                    u_old1,
                                    u_good1,
                                };
                                if self.peel_collinear_cap_pair(
                                    seed,
                                    &mut topo.boundary_face_map,
                                    &mut topo.locked_faces,
                                    &mut topo.surf_edges,
                                    is_interior,
                                    false,
                                ) {
                                    *topo = QualityTopology::build(self);
                                    return Ok(true);
                                }
                            }
                            (Some(u_good1), None) if same_face => {
                                let k_degen = if va == a { k3 } else { k4 };
                                let seed = CollinearCapSeed {
                                    ti,
                                    si1,
                                    si2,
                                    fid: fid1,
                                    m: vc,
                                    x: va,
                                    b,
                                    d,
                                    k_degen,
                                    good_t1: new_t1,
                                    u_old1,
                                    u_good1,
                                };
                                if self.peel_collinear_cap_pair(
                                    seed,
                                    &mut topo.boundary_face_map,
                                    &mut topo.locked_faces,
                                    &mut topo.surf_edges,
                                    is_interior,
                                    false,
                                ) {
                                    *topo = QualityTopology::build(self);
                                    return Ok(true);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // Mode B: 2-tet interior boundary quad swap (`2-2` flip across interior + exterior ring).
        for &(_, si1, _) in &b_slots[..b_len] {
            let (t1, fid1) = self.surf_tris[si1];
            let Some(u_old1) = unit_tri_normal(&self.pts, t1) else {
                continue;
            };
            for &(ea, ec) in &[(t1[0], t1[1]), (t1[1], t1[2]), (t1[2], t1[0])] {
                let ek = sorted_edge_key(ea, ec);
                if topo.brep_edge_segs.contains(&ek) {
                    continue;
                }
                let Some(edge_tris) = topo.surf_edge_to_tris.get(&ek) else {
                    continue;
                };
                if edge_tris.len() != 2 {
                    continue;
                }
                let si2 = if edge_tris[0] == si1 {
                    edge_tris[1]
                } else {
                    edge_tris[0]
                };
                let (t2, fid2) = self.surf_tris[si2];
                if fid1 != fid2 && topo.brep_edge_segs.contains(&ek) {
                    continue;
                }
                let Some(u_old2) = unit_tri_normal(&self.pts, t2) else {
                    continue;
                };
                if dot3(u_old1, u_old2) <= 0.999 {
                    continue;
                }
                let Some((va, vc, d)) = directed_edge_and_opp(t1, ea, ec) else {
                    continue;
                };
                let Some(b) = third_vertex(t2, va, vc) else {
                    continue;
                };
                if b == d {
                    continue;
                }
                let new_diag = sorted_edge_key(b, d);
                if topo.surf_edges.contains(&new_diag)
                    || topo.brep_edge_segs.contains(&new_diag)
                    || self.has_edge(b, d)
                {
                    continue;
                }

                let new_t1 = [va, b, d];
                let new_t2 = [b, vc, d];
                let (Some(u_new1), Some(u_new2)) = (
                    unit_tri_normal(&self.pts, new_t1),
                    unit_tri_normal(&self.pts, new_t2),
                ) else {
                    continue;
                };
                if dot3(u_new1, u_old1) <= 0.999 || dot3(u_new2, u_old1) <= 0.999 {
                    continue;
                }
                let new_fk1 = sorted_tri_key(new_t1[0], new_t1[1], new_t1[2]);
                let new_fk2 = sorted_tri_key(new_t2[0], new_t2[1], new_t2[2]);
                if topo.boundary_face_map.contains_key(&new_fk1)
                    || topo.boundary_face_map.contains_key(&new_fk2)
                {
                    continue;
                }

                let full_star = self.collect_edge_star(ti, va, vc);
                if full_star.is_empty() || !full_star.iter().all(|&st| self.is_valid_mesh_tet(st)) {
                    continue;
                }

                let mut int_star = Vec::new();
                let mut ext_star = Vec::new();
                for &st in &full_star {
                    if is_interior[st] {
                        int_star.push(st);
                    } else {
                        ext_star.push(st);
                    }
                }
                if int_star.len() != 2 {
                    continue;
                }

                let mut int_opp = BTreeSet::new();
                for &st in &int_star {
                    for &vx in &self.tets[st].v {
                        if vx != va && vx != vc && vx != b && vx != d {
                            int_opp.insert(vx);
                        }
                    }
                }
                if int_opp.len() != 1 {
                    continue;
                }
                let Some(&p_int) = int_opp.iter().next() else {
                    continue;
                };
                if !int_star.iter().all(|&st| {
                    let tv = self.tets[st].v;
                    tv.contains(&p_int) && (tv.contains(&d) || tv.contains(&b))
                }) {
                    continue;
                }
                if self.has_face_outside(b, d, p_int, &full_star) {
                    continue;
                }
                if fea_orient(self.pts[va], self.pts[d], self.pts[b], self.pts[p_int])?
                    != Orientation::Positive
                    || fea_orient(self.pts[b], self.pts[d], self.pts[vc], self.pts[p_int])?
                        != Orientation::Positive
                {
                    continue;
                }

                let old_min_sj = int_star
                    .iter()
                    .map(|&st| self.tet_sj(st))
                    .fold(f64::INFINITY, f64::min);
                let Some((int_cands, _)) = flip_improves_min_sj(
                    &self.pts,
                    old_min_sj,
                    [[va, d, b, p_int], [b, d, vc, p_int]],
                )?
                else {
                    continue;
                };
                if int_cands
                    .iter()
                    .any(|&cv| tet_vol_m3(&self.pts, cv) <= MIN_FEA_VOL_M3)
                {
                    continue;
                }

                let mut all_cands: Vec<[usize; 4]> = Vec::with_capacity(4);
                all_cands.extend_from_slice(&int_cands);

                let ext_ok = if ext_star.len() == 1 {
                    let ev = self.tets[ext_star[0]].v;
                    ev.contains(&b) && ev.contains(&d)
                } else if ext_star.len() == 2 {
                    let mut ext_opp = BTreeSet::new();
                    for &st in &ext_star {
                        for &vx in &self.tets[st].v {
                            if vx != va && vx != vc && vx != b && vx != d {
                                ext_opp.insert(vx);
                            }
                        }
                    }
                    if ext_opp.len() == 1
                        && let Some(&q_ext) = ext_opp.iter().next()
                        && q_ext != p_int
                        && !self.has_face_outside(b, d, q_ext, &full_star)
                        && fea_orient(self.pts[va], self.pts[b], self.pts[d], self.pts[q_ext])?
                            == Orientation::Positive
                        && fea_orient(self.pts[b], self.pts[vc], self.pts[d], self.pts[q_ext])?
                            == Orientation::Positive
                        && let (Some(e1), Some(e2)) = (
                            make_positive_tet(&self.pts, [va, b, d, q_ext])?,
                            make_positive_tet(&self.pts, [b, vc, d, q_ext])?,
                        )
                    {
                        all_cands.push(e1);
                        all_cands.push(e2);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !ext_ok {
                    continue;
                }

                let created = self.replace_cavity(&full_star, &all_cands)?;
                if is_interior.len() < self.tets.len() {
                    is_interior.resize(self.tets.len(), false);
                }
                for &ot in &full_star {
                    is_interior[ot] = false;
                }
                for (idx, &nt) in created.iter().enumerate() {
                    is_interior[nt] = idx < 2;
                }
                self.surf_tris[si1].0 = new_t1;
                self.surf_tris[si2].0 = new_t2;
                *topo = QualityTopology::build(self);
                return Ok(true);
            }
        }

        Ok(false)
    }

    fn split_flat_cap_by_interior_lift(
        &mut self,
        ti: usize,
        topo: &QualityTopology,
        bvh: &TriangleBvh,
        box_diag: f64,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v = self.tets[ti].v;
        let mut b_faces: Vec<(usize, usize)> = Vec::new();
        let mut int_nbrs: Vec<(usize, usize)> = Vec::new();

        for k in 0..4 {
            let fk = tet_opposite_face_key(v, k);
            if let Some(&si) = topo.boundary_face_map.get(&fk) {
                b_faces.push((k, si));
            } else if let Some(nb) = self.tets[ti].nbr[k]
                && self.is_valid_mesh_tet(nb)
                && is_interior[nb]
            {
                int_nbrs.push((k, nb));
            }
        }

        let mut candidates: Vec<[f64; 3]> = Vec::new();

        if !b_faces.is_empty() {
            let mut best_si = b_faces[0].1;
            let mut best_area = -1.0_f64;
            let mut n_out_sum = [0.0_f64; 3];
            for &(_, si) in &b_faces {
                let tri = self.surf_tris[si].0;
                let n_raw = cross3(
                    sub3(self.pts[tri[1]], self.pts[tri[0]]),
                    sub3(self.pts[tri[2]], self.pts[tri[0]]),
                );
                let area2 = norm3(n_raw);
                if area2.is_finite() && area2 > 1e-15 {
                    n_out_sum = add3(n_out_sum, n_raw);
                    if area2 > best_area {
                        best_area = area2;
                        best_si = si;
                    }
                }
            }

            let tri_ref = self.surf_tris[best_si].0;
            let pa = self.pts[tri_ref[0]];
            let pb = self.pts[tri_ref[1]];
            let pc = self.pts[tri_ref[2]];
            let e0 = norm3(sub3(pb, pa));
            let e1 = norm3(sub3(pc, pb));
            let e2 = norm3(sub3(pa, pc));
            let min_edge = e0.min(e1).min(e2);
            let avg_edge = (e0 + e1 + e2) / 3.0;
            let c_b = [
                (pa[0] + pb[0] + pc[0]) / 3.0,
                (pa[1] + pb[1] + pc[1]) / 3.0,
                (pa[2] + pb[2] + pc[2]) / 3.0,
            ];

            let mut normals_to_try = Vec::with_capacity(2);
            let n_sum_len = norm3(n_out_sum);
            if n_sum_len.is_finite() && n_sum_len > 1e-15 {
                normals_to_try.push(scale3(n_out_sum, -n_sum_len.recip()));
            }
            if let Some(u_ref) = unit_tri_normal(&self.pts, tri_ref) {
                normals_to_try.push(scale3(u_ref, -1.0));
            }

            for inward in normals_to_try {
                let t_min = (1e-4 * min_edge).max(1e-5);
                let local_thickness = bvh
                    .ray_intersect(c_b, inward, t_min, box_diag)
                    .map_or(box_diag, |h| h.t);
                if local_thickness.is_finite() && local_thickness > 1e-4 {
                    let lift1 = (0.25 * min_edge).min(0.35 * local_thickness);
                    let lift2 = (0.25 * avg_edge).min(0.35 * local_thickness);
                    let lift3 = (0.12 * min_edge).min(0.20 * local_thickness);
                    let lift4 = (0.04 * min_edge).min(0.10 * local_thickness);
                    for lift in [lift1, lift2, lift3, lift4] {
                        if lift.is_finite() && lift > 1e-5 {
                            candidates.push(add3(c_b, scale3(inward, lift)));
                        }
                    }
                }
            }
        }

        // Propose interior points inside well-shaped adjacent interior neighbors.
        for (k_int, nb) in int_nbrs {
            if is_flat_cap_or_degenerate(&self.pts, self.tets[nb].v) {
                continue;
            }
            let f_int = tet_opposite_face_oriented(v, k_int);
            let c_int = [
                (self.pts[f_int[0]][0] + self.pts[f_int[1]][0] + self.pts[f_int[2]][0]) / 3.0,
                (self.pts[f_int[0]][1] + self.pts[f_int[1]][1] + self.pts[f_int[2]][1]) / 3.0,
                (self.pts[f_int[0]][2] + self.pts[f_int[1]][2] + self.pts[f_int[2]][2]) / 3.0,
            ];
            let nb_v = self.tets[nb].v;
            if let Some(&w) = nb_v.iter().find(|&&vx| !f_int.contains(&vx)) {
                let pw = self.pts[w];
                candidates.push(add3(scale3(c_int, 0.85), scale3(pw, 0.15)));
                candidates.push(add3(scale3(c_int, 0.65), scale3(pw, 0.35)));
                candidates.push(add3(scale3(c_int, 0.50), scale3(pw, 0.50)));
            }
        }

        for p_cand in candidates {
            if !p_cand.iter().all(|x| x.is_finite()) {
                continue;
            }
            if bvh
                .point_distance_sq(p_cand)
                .is_none_or(|hit| hit.distance_sq <= 1e-12)
            {
                continue;
            }
            if winding_number(p_cand, &self.pts, &self.surf_tris) <= 0.5 {
                continue;
            }
            let p_idx = self.push_point(p_cand);
            if self.try_star_cavity_insert_including_seed(
                ti,
                p_idx,
                &topo.locked_faces,
                is_interior,
            )? {
                return Ok(true);
            }
            self.pop_unused_point(p_idx);
        }

        Ok(false)
    }

    fn try_star_cavity_insert_including_seed(
        &mut self,
        seed_tet: usize,
        p_idx: usize,
        locked_faces: &BTreeSet<[usize; 3]>,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        const MAX_CAVITY_TETS: usize = 64;

        let mut cavity = BTreeSet::new();
        cavity.insert(seed_tet);

        for _ in 0..MAX_CAVITY_TETS {
            let mut to_add = Vec::new();
            for &ct in &cavity {
                let ori = self.orient_against_tet(ct, p_idx)?;
                let vc = self.tets[ct].v;
                for k in 0..4 {
                    let nb_opt = self.tets[ct].nbr[k];
                    let is_internal = nb_opt.is_some_and(|nb| cavity.contains(&nb));
                    if is_internal {
                        continue;
                    }
                    if ori[k] != Orientation::Positive {
                        let fk = tet_opposite_face_key(vc, k);
                        if locked_faces.contains(&fk) {
                            return Ok(false);
                        }
                        let Some(nb) = nb_opt else {
                            return Ok(false);
                        };
                        if !self.is_valid_mesh_tet(nb) || !is_interior[nb] {
                            return Ok(false);
                        }
                        // Never enclose both sides of a locked face.
                        let vn = self.tets[nb].v;
                        let crosses_locked = (0..4).any(|nk| {
                            let f_nb = tet_opposite_face_key(vn, nk);
                            locked_faces.contains(&f_nb)
                                && self.tets[nb].nbr[nk]
                                    .is_some_and(|other| cavity.contains(&other))
                        });
                        if crosses_locked {
                            return Ok(false);
                        }
                        to_add.push(nb);
                    }
                }
            }
            if to_add.is_empty() {
                break;
            }
            for nb in to_add {
                cavity.insert(nb);
                if cavity.len() > MAX_CAVITY_TETS {
                    return Ok(false);
                }
            }
        }

        // Verify all outer faces see `p_idx` positively and no internal face is locked.
        let cavity_vec: Vec<usize> = cavity.iter().copied().collect();
        let mut raw_cands = Vec::new();
        let mut old_min_sj = f64::INFINITY;
        let mut old_min_vol = f64::INFINITY;

        for &ct in &cavity_vec {
            let vc = self.tets[ct].v;
            old_min_sj = old_min_sj.min(tet_sj_for_verts(&self.pts, vc));
            old_min_vol = old_min_vol.min(tet_vol_m3(&self.pts, vc));
            let ori = self.orient_against_tet(ct, p_idx)?;
            for k in 0..4 {
                let nb_opt = self.tets[ct].nbr[k];
                let is_internal =
                    nb_opt.is_some_and(|nb| self.tets[nb].alive && cavity.contains(&nb));
                let fk = tet_opposite_face_key(vc, k);
                if is_internal {
                    if locked_faces.contains(&fk) {
                        return Ok(false);
                    }
                } else {
                    if ori[k] != Orientation::Positive {
                        return Ok(false);
                    }
                    let mut cand = vc;
                    cand[k] = p_idx;
                    raw_cands.push(cand);
                }
            }
        }

        if raw_cands.len() < 4 {
            return Ok(false);
        }

        let mut pos_cands = Vec::with_capacity(raw_cands.len());
        let mut new_min_sj = f64::INFINITY;
        let mut new_min_vol = f64::INFINITY;
        for cand in raw_cands {
            let Some(pos_v) = is_fea_positive_tet(&self.pts, cand)? else {
                return Ok(false);
            };
            new_min_sj = new_min_sj.min(tet_sj_for_verts(&self.pts, pos_v));
            new_min_vol = new_min_vol.min(tet_vol_m3(&self.pts, pos_v));
            pos_cands.push(pos_v);
        }

        let vol_ok =
            new_min_vol > MIN_FEA_VOL_M3 || (old_min_vol > 0.0 && new_min_vol > old_min_vol * 1.25);
        let sj_ok = new_min_sj >= FLAT_CAP_SJ_THRESH || new_min_sj > old_min_sj * 1.5 + 1e-6;
        if !vol_ok || !sj_ok {
            return Ok(false);
        }

        self.replace_interior_cavity(&cavity_vec, &pos_cands, is_interior)?;
        Ok(true)
    }

    fn try_split_cap_boundary_edge(
        &mut self,
        ti: usize,
        topo: &QualityTopology,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        const MIN_SPLIT_EDGE_LEN_SQ: f64 = 1e-6;
        let v = self.tets[ti].v;
        let mut candidate_edges: Vec<(usize, usize, f64)> = Vec::new();
        for k in 0..4 {
            let fk = tet_opposite_face_key(v, k);
            if let Some(&si) = topo.boundary_face_map.get(&fk) {
                let tri = self.surf_tris[si].0;
                candidate_edges.extend_from_slice(&tri_edges_by_desc_len_sq(&self.pts, tri));
            }
        }
        candidate_edges.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut seen = BTreeSet::new();
        for (u, w, len_sq) in candidate_edges {
            if len_sq <= MIN_SPLIT_EDGE_LEN_SQ || !seen.insert((u, w)) {
                continue;
            }
            if let Some(m_idx) =
                self.try_insert_edge_midpoint_exempt(u, w, Some(&topo.locked_faces), Some((u, w)))?
            {
                let mut split_map = BTreeMap::new();
                split_map.insert(sorted_edge_key(u, w), m_idx);
                self.apply_surface_splits(&split_map, &BTreeMap::new());
                *is_interior = self.classify_interior_tets();
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn run_klincsek_pass(
        &mut self,
        topo: &QualityTopology,
        is_interior: &mut Vec<bool>,
    ) -> Result<usize, SimError> {
        let candidates: Vec<usize> = (0..self.tets.len().min(is_interior.len()))
            .filter(|&ti| {
                is_interior[ti]
                    && self.is_valid_mesh_tet(ti)
                    && self.tet_sj(ti) < KLINCSEK_SJ_THRESH
            })
            .collect();

        let mut ops = 0usize;
        for &ti in &candidates {
            if !self.is_valid_mesh_tet(ti)
                || !is_interior[ti]
                || self.tet_sj(ti) >= KLINCSEK_SJ_THRESH
            {
                continue;
            }
            if self.try_quality_23_flip(ti, &topo.locked_faces, is_interior)?
                || self.try_klincsek_edge_removal(ti, topo, is_interior)?
            {
                ops += 1;
            }
        }
        Ok(ops)
    }

    fn try_quality_23_flip(
        &mut self,
        ti: usize,
        locked_faces: &BTreeSet<[usize; 3]>,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v0 = self.tets[ti].v;
        let nbrs = self.tets[ti].nbr;
        let sj0 = self.tet_sj(ti);

        for k in 0..4 {
            let fk = tet_opposite_face_key(v0, k);
            if locked_faces.contains(&fk) {
                continue;
            }
            let Some(t1) = nbrs[k] else {
                continue;
            };
            if !self.is_valid_mesh_tet(t1) || !is_interior[t1] {
                continue;
            }
            let a = v0[k];
            let [p, q, r] = tet_opposite_face_oriented(v0, k);
            let Some(&b) = self.tets[t1]
                .v
                .iter()
                .find(|&&vx| vx != p && vx != q && vx != r)
            else {
                continue;
            };
            if b == a || self.has_edge(a, b) {
                continue;
            }
            if !super::recovery::segment_crosses_triangle(
                self.pts[a],
                self.pts[b],
                self.pts[p],
                self.pts[q],
                self.pts[r],
            )? {
                continue;
            }
            let old_min_sj = sj0.min(self.tet_sj(t1));
            if let Some((pos_cands, new_min_sj)) = flip_improves_min_sj(
                &self.pts,
                old_min_sj,
                [[a, b, p, q], [a, b, q, r], [a, b, r, p]],
            )? && new_min_sj > old_min_sj + 1e-6
                && pos_cands.iter().all(|&cv| tet_vol_m3(&self.pts, cv) > 0.0)
            {
                self.replace_interior_cavity(&[ti, t1], &pos_cands, is_interior)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn ordered_ntet_star_ring(
        &self,
        star: &[usize],
        u: usize,
        v: usize,
    ) -> Option<([usize; MAX_KLINCSEK_RING], usize)> {
        let n = star.len();
        if !(3..=MAX_KLINCSEK_RING).contains(&n) {
            return None;
        }
        let mut link_edges = [(0usize, 0usize); MAX_KLINCSEK_RING];
        for (idx, &st) in star.iter().enumerate() {
            if !self.tets[st].alive || star[..idx].contains(&st) {
                return None;
            }
            let tet = &self.tets[st];
            let mut pair = [0usize; 2];
            let mut count = 0usize;
            for (&vk, &nb_opt) in tet.v.iter().zip(tet.nbr.iter()) {
                if vk == u || vk == v {
                    continue;
                }
                if count >= 2 {
                    return None;
                }
                let nb = nb_opt?;
                if nb == st || !star.contains(&nb) || !self.tets[nb].alive {
                    return None;
                }
                pair[count] = vk;
                count += 1;
            }
            if count != 2 {
                return None;
            }
            link_edges[idx] = (pair[0], pair[1]);
        }

        let mut ring = [0usize; MAX_KLINCSEK_RING];
        ring[0] = link_edges[0].0;
        ring[1] = link_edges[0].1;
        let mut used = [false; MAX_KLINCSEK_RING];
        used[0] = true;

        for pos in 2..=n {
            let cur = ring[pos - 1];
            let mut next_v = None;
            for i in 1..n {
                if !used[i] {
                    let (a, b) = link_edges[i];
                    if a == cur {
                        used[i] = true;
                        next_v = Some(b);
                        break;
                    }
                    if b == cur {
                        used[i] = true;
                        next_v = Some(a);
                        break;
                    }
                }
            }
            let nv = next_v?;
            if pos < n {
                if ring[..pos].contains(&nv) {
                    return None;
                }
                ring[pos] = nv;
            } else if nv != ring[0] {
                return None;
            }
        }
        Some((ring, n))
    }

    fn try_klincsek_edge_removal(
        &mut self,
        ti: usize,
        topo: &QualityTopology,
        is_interior: &mut Vec<bool>,
    ) -> Result<bool, SimError> {
        let v = self.tets[ti].v;
        let edges = [
            (v[0], v[1]),
            (v[0], v[2]),
            (v[0], v[3]),
            (v[1], v[2]),
            (v[1], v[3]),
            (v[2], v[3]),
        ];

        for (a, b) in edges {
            if topo.surf_edges.contains(&sorted_edge_key(a, b)) {
                continue;
            }
            let star = self.collect_edge_star(ti, a, b);
            let n = star.len();
            if !(3..=MAX_KLINCSEK_RING).contains(&n)
                || !star
                    .iter()
                    .all(|&st| self.is_valid_mesh_tet(st) && is_interior[st])
                || self.star_deletes_locked_face(&star, a, b, Some(&topo.locked_faces))
            {
                continue;
            }
            let Some((mut ring, _)) = self.ordered_ntet_star_ring(&star, a, b) else {
                continue;
            };

            let orient_01 = fea_orient(
                self.pts[b],
                self.pts[a],
                self.pts[ring[0]],
                self.pts[ring[1]],
            )?;
            match orient_01 {
                Orientation::Positive => {}
                Orientation::Negative => ring[1..n].reverse(),
                Orientation::Zero => continue,
            }

            let old_min_sj = star
                .iter()
                .map(|&st| self.tet_sj(st))
                .fold(f64::INFINITY, f64::min);
            let old_min_vol = star
                .iter()
                .map(|&st| tet_vol_m3(&self.pts, self.tets[st].v))
                .fold(f64::INFINITY, f64::min);

            let mut diag_ok = [[true; MAX_KLINCSEK_RING]; MAX_KLINCSEK_RING];
            for i in 0..n {
                for j in (i + 2)..n {
                    if i == 0 && j == n - 1 {
                        continue;
                    }
                    let vi = ring[i];
                    let vj = ring[j];
                    diag_ok[i][j] = !self.has_face_outside(a, vi, vj, &star)
                        && !self.has_face_outside(b, vi, vj, &star);
                }
            }

            let mut tri_score =
                [[[-1.0_f64; MAX_KLINCSEK_RING]; MAX_KLINCSEK_RING]; MAX_KLINCSEK_RING];
            for i in 0..n {
                for k in (i + 1)..n {
                    for j in (k + 1)..n {
                        let vi = ring[i];
                        let vk = ring[k];
                        let vj = ring[j];
                        if self.has_face_outside(vi, vk, vj, &star) {
                            continue;
                        }
                        if fea_orient(self.pts[vi], self.pts[vk], self.pts[vj], self.pts[a])?
                            != Orientation::Positive
                            || fea_orient(self.pts[vi], self.pts[vj], self.pts[vk], self.pts[b])?
                                != Orientation::Positive
                        {
                            continue;
                        }
                        let ta = [vi, vk, vj, a];
                        let tb = [vi, vj, vk, b];
                        let va_m3 = tet_vol_m3(&self.pts, ta);
                        let vb_m3 = tet_vol_m3(&self.pts, tb);
                        if !va_m3.is_finite() || !vb_m3.is_finite() || va_m3 <= 0.0 || vb_m3 <= 0.0
                        {
                            continue;
                        }
                        if old_min_vol <= MIN_FEA_VOL_M3
                            && (va_m3 <= MIN_FEA_VOL_M3 || vb_m3 <= MIN_FEA_VOL_M3)
                        {
                            continue;
                        }
                        let sj =
                            tet_sj_for_verts(&self.pts, ta).min(tet_sj_for_verts(&self.pts, tb));
                        if sj.is_finite() && sj > 0.0 {
                            tri_score[i][k][j] = sj;
                        }
                    }
                }
            }

            let mut dp = [[-1.0_f64; MAX_KLINCSEK_RING]; MAX_KLINCSEK_RING];
            let mut split = [[0usize; MAX_KLINCSEK_RING]; MAX_KLINCSEK_RING];
            for (i, row) in dp.iter_mut().enumerate().take(n - 1) {
                row[i + 1] = f64::INFINITY;
            }
            for len in 2..n {
                for i in 0..(n - len) {
                    let j = i + len;
                    if len < n - 1 && !diag_ok[i][j] {
                        dp[i][j] = -1.0;
                        continue;
                    }
                    let mut best = -1.0_f64;
                    let mut best_k = 0usize;
                    for k in (i + 1)..j {
                        let s = tri_score[i][k][j].min(dp[i][k]).min(dp[k][j]);
                        if s > best {
                            best = s;
                            best_k = k;
                        }
                    }
                    dp[i][j] = best;
                    split[i][j] = best_k;
                }
            }

            let best_min_sj = dp[0][n - 1];
            if !best_min_sj.is_finite() || best_min_sj <= old_min_sj + 1e-6 {
                continue;
            }

            // Reconstruct the `n - 2` link triangles iteratively.
            let mut cands = Vec::with_capacity(2 * (n - 2));
            let mut segs = Vec::with_capacity(n);
            segs.push((0usize, n - 1));
            while let Some((i, j)) = segs.pop() {
                if j <= i + 1 {
                    continue;
                }
                let k = split[i][j];
                if k <= i || k >= j {
                    cands.clear();
                    break;
                }
                cands.push([a, ring[i], ring[k], ring[j]]);
                cands.push([b, ring[i], ring[j], ring[k]]);
                segs.push((i, k));
                segs.push((k, j));
            }
            if cands.len() != 2 * (n - 2) {
                continue;
            }

            let mut pos_cands = Vec::with_capacity(cands.len());
            let mut verified_min_sj = f64::INFINITY;
            let mut valid = true;
            for cand in cands {
                if let Some(pos_v) = is_fea_positive_tet(&self.pts, cand)? {
                    verified_min_sj = verified_min_sj.min(tet_sj_for_verts(&self.pts, pos_v));
                    pos_cands.push(pos_v);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || verified_min_sj <= old_min_sj + 1e-6 {
                continue;
            }

            self.replace_interior_cavity(&star, &pos_cands, is_interior)?;
            return Ok(true);
        }

        Ok(false)
    }

    fn smooth_interior_vertices(&mut self, is_interior: &[bool]) -> Result<usize, SimError> {
        const SMOOTH_PASSES: usize = 3;

        let mut boundary_verts = BTreeSet::new();
        for &(tri, _) in &self.surf_tris {
            boundary_verts.extend(tri);
        }
        for chain in self.edge_chains.values() {
            boundary_verts.extend(chain.iter().copied());
        }

        let free_verts: Vec<usize> = (0..self.pts.len())
            .filter(|&vi| {
                !self.is_super_vertex(vi)
                    && !boundary_verts.contains(&vi)
                    && !self.vert_tets[vi].is_empty()
                    && self.vert_tets[vi]
                        .iter()
                        .all(|&ti| self.is_valid_mesh_tet(ti) && is_interior[ti])
            })
            .collect();

        if free_verts.is_empty() {
            return Ok(0);
        }

        let mut total_moved = 0usize;
        for _pass in 0..SMOOTH_PASSES {
            let mut pass_moved = 0usize;
            for &vi in &free_verts {
                let star: Vec<usize> = self.vert_tets[vi]
                    .iter()
                    .copied()
                    .filter(|&ti| self.is_valid_mesh_tet(ti) && is_interior[ti])
                    .collect();
                if star.is_empty() {
                    continue;
                }

                let mut old_min_sj = f64::INFINITY;
                let mut old_sum_sj = 0.0_f64;
                let mut old_min_vol = f64::INFINITY;
                for &ti in &star {
                    let sj = self.tet_sj(ti);
                    old_min_sj = old_min_sj.min(sj);
                    old_sum_sj += sj;
                    old_min_vol = old_min_vol.min(tet_vol_m3(&self.pts, self.tets[ti].v));
                }
                if old_min_sj >= SMOOTH_SJ_THRESH && old_min_vol > MIN_FEA_VOL_M3 {
                    continue;
                }
                let old_mean_sj = old_sum_sj / (star.len() as f64);
                let min_improve = if old_min_sj < KLINCSEK_SJ_THRESH {
                    (old_min_sj * 0.50).max(5e-3)
                } else {
                    (old_min_sj * 0.20).max(5e-3)
                };

                let p_orig = self.pts[vi];
                let (h_star, min_edge_star, targets) =
                    self.compute_star_smoothing_targets(vi, &star);
                if h_star <= 1e-12 {
                    continue;
                }
                let max_disp = if old_min_sj < KLINCSEK_SJ_THRESH {
                    0.50 * h_star
                } else {
                    0.10 * min_edge_star
                };

                let mut best_pt = p_orig;
                let mut best_sj = old_min_sj;

                for target in targets {
                    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
                        let cand = add3(p_orig, scale3(sub3(target, p_orig), alpha));
                        if norm3(sub3(cand, p_orig)) > max_disp {
                            continue;
                        }
                        if let Some((sj, mean_sj)) =
                            self.eval_vertex_move_min_sj(vi, &star, cand, old_min_vol)?
                            && sj > best_sj + min_improve
                            && mean_sj >= old_mean_sj
                        {
                            best_sj = sj;
                            best_pt = cand;
                        }
                    }
                }

                // Active-set min-SJ coordinate-axis and worst-face micro-step ascent.
                for _sub in 0..2 {
                    let mut worst_ti = star[0];
                    let mut worst_sj = f64::INFINITY;
                    self.pts[vi] = best_pt;
                    for &ti in &star {
                        let sj = self.tet_sj(ti);
                        if sj < worst_sj {
                            worst_sj = sj;
                            worst_ti = ti;
                        }
                    }
                    let worst_n = worst_face_inward_normal(&self.pts, self.tets[worst_ti].v, vi);
                    let mut dirs = [
                        [1.0, 0.0, 0.0],
                        [-1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, -1.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ];
                    let n_dirs = if let Some(nw) = worst_n {
                        dirs[6] = nw;
                        dirs[7] = scale3(nw, -1.0);
                        8
                    } else {
                        6
                    };

                    let mut sub_improved = false;
                    let base_pt = best_pt;
                    for &dir in &dirs[..n_dirs] {
                        for frac in [0.15_f64, 0.05, 0.015, 0.004] {
                            let cand = add3(base_pt, scale3(dir, frac * h_star));
                            if norm3(sub3(cand, p_orig)) > max_disp {
                                continue;
                            }
                            if let Some((sj, mean_sj)) =
                                self.eval_vertex_move_min_sj(vi, &star, cand, old_min_vol)?
                                && sj > best_sj + min_improve
                                && mean_sj >= old_mean_sj
                            {
                                best_sj = sj;
                                best_pt = cand;
                                sub_improved = true;
                            }
                        }
                    }
                    if !sub_improved {
                        break;
                    }
                }

                if best_sj > old_min_sj + min_improve {
                    self.pts[vi] = best_pt;
                    pass_moved += 1;
                } else {
                    self.pts[vi] = p_orig;
                }
            }
            total_moved += pass_moved;
            if pass_moved == 0 {
                break;
            }
        }

        Ok(total_moved)
    }

    fn compute_star_smoothing_targets(
        &self,
        vi: usize,
        star: &[usize],
    ) -> (f64, f64, [[f64; 3]; 3]) {
        let p_vi = self.pts[vi];
        let mut edge_sum = 0.0_f64;
        let mut min_edge_star = f64::INFINITY;
        let mut edge_cnt = 0usize;

        let mut odt_sum = [0.0_f64; 3];
        let mut odt_w_sum = 0.0_f64;
        let mut bary_sum = [0.0_f64; 3];
        let mut bary_w_sum = 0.0_f64;
        let mut lap_sum = [0.0_f64; 3];

        for &ti in star {
            let tv = self.tets[ti].v;
            let mut opp = [0usize; 3];
            let mut o_len = 0usize;
            for &vx in &tv {
                if vx != vi {
                    if o_len < 3 {
                        opp[o_len] = vx;
                    }
                    o_len += 1;
                    let elen = norm3(sub3(self.pts[vx], p_vi));
                    edge_sum += elen;
                    min_edge_star = min_edge_star.min(elen);
                    edge_cnt += 1;
                }
            }
            let opp_cent = [
                (self.pts[opp[0]][0] + self.pts[opp[1]][0] + self.pts[opp[2]][0]) / 3.0,
                (self.pts[opp[0]][1] + self.pts[opp[1]][1] + self.pts[opp[2]][1]) / 3.0,
                (self.pts[opp[0]][2] + self.pts[opp[1]][2] + self.pts[opp[2]][2]) / 3.0,
            ];
            lap_sum = add3(lap_sum, opp_cent);

            let c = [
                self.pts[tv[0]],
                self.pts[tv[1]],
                self.pts[tv[2]],
                self.pts[tv[3]],
            ];
            // Normalize volume weight by local edge-cube so graded transitions are not skewed
            // toward coarse neighbor tets.
            let mut rms_sq = 0.0_f64;
            for i in 0..4 {
                for j in (i + 1)..4 {
                    rms_sq += norm_sq3(sub3(c[j], c[i]));
                }
            }
            let l_cube = ((rms_sq / 6.0).sqrt()).powi(3).max(1e-18);
            let vol6 = tet_det4(c[0], c[1], c[2], c[3]).abs();
            let w = (vol6 / l_cube).max(1e-6);
            let tet_cent = [
                0.25 * (c[0][0] + c[1][0] + c[2][0] + c[3][0]),
                0.25 * (c[0][1] + c[1][1] + c[2][1] + c[3][1]),
                0.25 * (c[0][2] + c[1][2] + c[2][2] + c[3][2]),
            ];
            bary_sum = add3(bary_sum, scale3(tet_cent, w));
            bary_w_sum += w;

            let cc = tet_circumcenter_safe(c[0], c[1], c[2], c[3]).unwrap_or(opp_cent);
            odt_sum = add3(odt_sum, scale3(cc, w));
            odt_w_sum += w;
        }

        let h_star = if edge_cnt > 0 {
            edge_sum / (edge_cnt as f64)
        } else {
            0.0
        };
        if !min_edge_star.is_finite() {
            min_edge_star = h_star;
        }
        let inv_n = (star.len() as f64).recip();
        let x_lap = scale3(lap_sum, inv_n);
        let x_bary = if bary_w_sum > 0.0 {
            scale3(bary_sum, bary_w_sum.recip())
        } else {
            x_lap
        };
        let x_odt_raw = if odt_w_sum > 0.0 {
            scale3(odt_sum, odt_w_sum.recip())
        } else {
            x_lap
        };
        // Clamp ODT target step to 2 * h_star so near-flat tets cannot pull too far.
        let odt_disp = sub3(x_odt_raw, p_vi);
        let odt_len = norm3(odt_disp);
        let x_odt = if odt_len > 2.0 * h_star && odt_len > 1e-15 {
            add3(p_vi, scale3(odt_disp, (2.0 * h_star) / odt_len))
        } else {
            x_odt_raw
        };

        (h_star, min_edge_star, [x_odt, x_bary, x_lap])
    }

    fn eval_vertex_move_min_sj(
        &self,
        vi: usize,
        star: &[usize],
        cand: [f64; 3],
        old_min_vol: f64,
    ) -> Result<Option<(f64, f64)>, SimError> {
        if !cand.iter().all(|x| x.is_finite()) {
            return Ok(None);
        }
        let mut min_sj = f64::INFINITY;
        let mut sum_sj = 0.0_f64;
        for &ti in star {
            let v = self.tets[ti].v;
            let c = [
                if v[0] == vi { cand } else { self.pts[v[0]] },
                if v[1] == vi { cand } else { self.pts[v[1]] },
                if v[2] == vi { cand } else { self.pts[v[2]] },
                if v[3] == vi { cand } else { self.pts[v[3]] },
            ];
            if fea_orient(c[0], c[1], c[2], c[3])? != Orientation::Positive {
                return Ok(None);
            }
            let det4 = tet_det4(c[0], c[1], c[2], c[3]);
            if !det4.is_finite() || det4 <= 0.0 {
                return Ok(None);
            }
            let c_m = [
                scale3(c[0], MM_TO_M),
                scale3(c[1], MM_TO_M),
                scale3(c[2], MM_TO_M),
                scale3(c[3], MM_TO_M),
            ];
            let vol_m3 = tet_det4(c_m[0], c_m[1], c_m[2], c_m[3]) / 6.0;
            if !vol_m3.is_finite() || vol_m3 <= 0.0 {
                return Ok(None);
            }
            if old_min_vol <= MIN_FEA_VOL_M3 && vol_m3 < old_min_vol {
                return Ok(None);
            }
            if old_min_vol > MIN_FEA_VOL_M3 && vol_m3 <= MIN_FEA_VOL_M3 {
                return Ok(None);
            }
            let sj = tet_min_scaled_jacobian(c);
            if !sj.is_finite() || sj <= 0.0 {
                return Ok(None);
            }
            min_sj = min_sj.min(sj);
            sum_sj += sj;
        }
        Ok(Some((min_sj, sum_sj / (star.len() as f64))))
    }
}

fn tet_circumcenter_safe(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<[f64; 3]> {
    let a = sub3(p1, p0);
    let b = sub3(p2, p0);
    let c = sub3(p3, p0);
    let bxc = cross3(b, c);
    let cxa = cross3(c, a);
    let axb = cross3(a, b);
    let det = dot3(a, bxc);
    let scale = norm3(a) * norm3(b) * norm3(c);
    if !det.is_finite() || !scale.is_finite() || det.abs() <= 1e-6 * scale {
        return None;
    }
    let num = add3(
        add3(scale3(bxc, norm_sq3(a)), scale3(cxa, norm_sq3(b))),
        scale3(axb, norm_sq3(c)),
    );
    let cc = add3(p0, scale3(num, (2.0 * det).recip()));
    cc.iter().all(|x| x.is_finite()).then_some(cc)
}

fn worst_face_inward_normal(pts: &[[f64; 3]], v: [usize; 4], vi: usize) -> Option<[f64; 3]> {
    let mut opp = [0usize; 3];
    let mut idx = 0usize;
    for &vx in &v {
        if vx != vi {
            if idx < 3 {
                opp[idx] = vx;
            }
            idx += 1;
        }
    }
    if idx != 3 {
        return None;
    }
    let pa = pts[opp[0]];
    let pb = pts[opp[1]];
    let pc = pts[opp[2]];
    let n = cross3(sub3(pb, pa), sub3(pc, pa));
    let len = norm3(n);
    if !len.is_finite() || len <= 1e-15 {
        return None;
    }
    let mut unit = scale3(n, len.recip());
    if dot3(unit, sub3(pts[vi], pa)) < 0.0 {
        unit = scale3(unit, -1.0);
    }
    Some(unit)
}
