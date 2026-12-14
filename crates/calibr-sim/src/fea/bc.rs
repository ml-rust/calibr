//! Boundary-condition validation and structural DOF partitioning.

use std::collections::{BTreeMap, BTreeSet};

use cadr::brep::{BrepModel, Surface};

use super::types::{DirichletBc, LoadCsys, TargetGeometry};
use crate::error::{SimError, add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};
use crate::mesher::{
    AnalysisImprintMap, ElementOrder, LocalizedRegionSpec, TetMesh, sorted_edge_key,
};

/// Validates Dirichlet boundary conditions before stiffness assembly, rejecting out-of-range
/// nodes, non-finite values, or under-constrained rigid-body modes.
pub fn check_boundary_conditions(num_nodes: usize, bcs: &[DirichletBc]) -> Result<(), SimError> {
    if num_nodes == 0 {
        return Err(SimError::InvalidParameter(
            "cannot validate boundary conditions on empty mesh".to_string(),
        ));
    }

    let mut fixed = vec![[false; 3]; num_nodes];
    for bc in bcs {
        for &p in &bc.prescribed_mm {
            if !p.is_finite() {
                return Err(SimError::InvalidParameter(format!(
                    "non-finite prescribed displacement {p} mm"
                )));
            }
        }
        for &n in &bc.nodes {
            if n >= num_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "Dirichlet BC references node {n} >= num_nodes ({num_nodes})"
                )));
            }
            for d in 0..3 {
                if bc.fix_xyz[d] {
                    fixed[n][d] = true;
                }
            }
        }
    }

    let mut total_dofs = 0usize;
    let mut axis_counts = [0usize; 3];
    let mut constrained_nodes = 0usize;
    let mut perp_nodes = [0usize; 3];

    for flags in &fixed {
        let mut any = false;
        for d in 0..3 {
            if flags[d] {
                total_dofs += 1;
                axis_counts[d] += 1;
                any = true;
            }
        }
        if any {
            constrained_nodes += 1;
            if flags[1] || flags[2] {
                perp_nodes[0] += 1;
            }
            if flags[0] || flags[2] {
                perp_nodes[1] += 1;
            }
            if flags[0] || flags[1] {
                perp_nodes[2] += 1;
            }
        }
    }

    if total_dofs < 6 {
        return Err(SimError::Solver(format!(
            "under-constrained boundary conditions: {total_dofs} fixed DOFs (< 6 rigid-body modes)"
        )));
    }
    if constrained_nodes < 3 {
        return Err(SimError::Solver(format!(
            "under-constrained boundary conditions: only {constrained_nodes} constrained nodes (< 3 required to lock rotations)"
        )));
    }
    for d in 0..3 {
        if axis_counts[d] == 0 {
            return Err(SimError::Solver(format!(
                "under-constrained boundary conditions: no nodal restraint along axis {d}"
            )));
        }
        if perp_nodes[d] < 2 {
            return Err(SimError::Solver(format!(
                "under-constrained boundary conditions: fewer than 2 nodes restrain rotation about axis {d}"
            )));
        }
    }
    Ok(())
}

/// Checks full geometric rank-6 rigid-body restraint of Dirichlet supports using nodal coordinates.
pub(crate) fn check_geometric_rigid_body_modes(
    mesh: &TetMesh,
    bcs: &[DirichletBc],
) -> Result<(), SimError> {
    check_boundary_conditions(mesh.nodes.len(), bcs)?;
    let (fixed, _) = collect_dirichlet_maps(mesh.nodes.len(), bcs)?;

    let mut centroid = [0.0_f64; 3];
    for &p in &mesh.nodes {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    let inv_n = (mesh.nodes.len() as f64).recip();
    centroid = scale3(centroid, inv_n);

    let mut char_len = 0.0_f64;
    for &p in &mesh.nodes {
        char_len = char_len.max(norm3(sub3(p, centroid)));
    }
    let inv_l = if char_len > 1e-12 {
        char_len.recip()
    } else {
        1.0
    };

    // Build 6x6 Gram matrix G = R_c^T R_c over all restrained DOFs in dimensionless centered coords.
    let mut gram = [[0.0_f64; 6]; 6];
    for (ni, flags) in fixed.iter().enumerate() {
        let p = scale3(sub3(mesh.nodes[ni], centroid), inv_l);
        for (d, &is_fixed) in flags.iter().enumerate() {
            if !is_fixed {
                continue;
            }
            let row = match d {
                0 => [1.0, 0.0, 0.0, 0.0, p[2], -p[1]],
                1 => [0.0, 1.0, 0.0, -p[2], 0.0, p[0]],
                _ => [0.0, 0.0, 1.0, p[1], -p[0], 0.0],
            };
            for (gram_row, &rr) in gram.iter_mut().zip(row.iter()) {
                for (cell, &rc) in gram_row.iter_mut().zip(row.iter()) {
                    *cell += rr * rc;
                }
            }
        }
    }

    // Check strict positive definiteness via 6x6 Cholesky factorization with normalized pivots.
    let diag_max = (0..6).map(|i| gram[i][i]).fold(0.0_f64, f64::max);
    if diag_max <= 0.0 {
        return Err(SimError::Solver(
            "geometric rigid-body constraint matrix is zero".to_string(),
        ));
    }
    let mut l_mat = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        let mut s = gram[i][i];
        for &k_val in l_mat[i].iter().take(i) {
            s -= k_val * k_val;
        }
        if s <= 1e-10 * diag_max {
            return Err(SimError::Solver(
                "boundary conditions leave a collinear or planar rigid-body mode unrestrained"
                    .to_string(),
            ));
        }
        l_mat[i][i] = s.sqrt();
        for j in (i + 1)..6 {
            let mut off = gram[j][i];
            for (&ljk, &lik) in l_mat[j].iter().zip(l_mat[i].iter()).take(i) {
                off -= ljk * lik;
            }
            l_mat[j][i] = off / l_mat[i][i];
        }
    }
    Ok(())
}

pub(super) fn validate_mesh_for_fea(mesh: &TetMesh) -> Result<(), SimError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SimError::MeshQuality(
            "mesh contains zero nodes or elements".to_string(),
        ));
    }
    let expected = match mesh.order {
        ElementOrder::Tet4 => 4,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => 10,
    };
    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() != expected || elem.iter().any(|&n| n >= mesh.nodes.len()) {
            return Err(SimError::MeshQuality(format!(
                "element {ei} has invalid arity ({} vs {expected}) or out-of-range node index",
                elem.len()
            )));
        }
    }
    let rep = mesh.quality_report();
    if !rep.is_valid {
        return Err(SimError::MeshQuality(format!(
            "mesh quality check failed: inverted={}, min_vol={:.3e}, min_det_j={:.3e}",
            rep.inverted_elements, rep.min_volume_mm3, rep.min_gauss_det_j
        )));
    }
    Ok(())
}

type DirichletMaps = (Vec<[bool; 3]>, Vec<[f64; 3]>);

pub(super) fn collect_dirichlet_maps(
    num_nodes: usize,
    bcs: &[DirichletBc],
) -> Result<DirichletMaps, SimError> {
    let mut fixed = vec![[false; 3]; num_nodes];
    let mut values = vec![[0.0_f64; 3]; num_nodes];
    for bc in bcs {
        for &n in &bc.nodes {
            if n >= num_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "Dirichlet BC references node {n} >= {num_nodes}"
                )));
            }
            for d in 0..3 {
                if bc.fix_xyz[d] {
                    fixed[n][d] = true;
                    values[n][d] = bc.prescribed_mm[d];
                }
            }
        }
    }
    Ok((fixed, values))
}

pub(super) fn partition_structural_dofs(
    fixed_mask: &[[bool; 3]],
    prescribed: &[[f64; 3]],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut free = Vec::new();
    let mut cons = Vec::new();
    let mut u_c = Vec::new();
    for (ni, (flags, vals)) in fixed_mask.iter().zip(prescribed.iter()).enumerate() {
        for d in 0..3 {
            let g = 3 * ni + d;
            if flags[d] {
                cons.push(g);
                u_c.push(vals[d]);
            } else {
                free.push(g);
            }
        }
    }
    (free, cons, u_c)
}

pub(super) fn build_global_to_free_map(n_dof: usize, free: &[usize]) -> Vec<Option<usize>> {
    let mut map = vec![None; n_dof];
    for (f_idx, &g_dof) in free.iter().enumerate() {
        map[g_dof] = Some(f_idx);
    }
    map
}

/// Resolved mesh nodes, boundary triangles, edge segments, and planarity diagnostics for a
/// [`TargetGeometry`].
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedTarget {
    pub(crate) nodes: BTreeSet<usize>,
    pub(crate) triangles: Vec<[usize; 3]>,
    pub(crate) edge_segments: Vec<[usize; 2]>,
    pub(crate) is_planar: bool,
    pub(crate) average_normal: Option<[f64; 3]>,
}

fn check_point_in_patch_on_mesh(
    region: &LocalizedRegionSpec,
    surface: Option<&Surface>,
    p: [f64; 3],
    fallback_normal: [f64; 3],
) -> bool {
    match region {
        LocalizedRegionSpec::CircularPatch {
            center_mm,
            diameter_mm,
            ..
        } => {
            let c = surface
                .and_then(|s| {
                    s.uv_project(*center_mm)
                        .ok()
                        .and_then(|(u, v)| s.try_eval(u, v).ok())
                })
                .unwrap_or(*center_mm);
            norm3(sub3(p, c)) <= 0.5 * diameter_mm + 1e-6
        }
        LocalizedRegionSpec::RectPatch {
            center_mm,
            width_mm,
            height_mm,
            tangent_u,
            ..
        } => {
            let (c, e_n) = if let Some(s) = surface
                && let Ok((u, v)) = s.uv_project(*center_mm)
                && let Ok(q) = s.try_eval(u, v)
                && let Ok(n) = s.try_normal(u, v)
            {
                let n_len = norm3(n);
                let n_unit = if n_len > 1e-12 {
                    scale3(n, n_len.recip())
                } else {
                    fallback_normal
                };
                (q, n_unit)
            } else {
                (*center_mm, fallback_normal)
            };
            let mut u_cand = sub3(*tangent_u, scale3(e_n, dot3(*tangent_u, e_n)));
            if norm3(u_cand) <= 1e-12 {
                u_cand = if e_n[0].abs() < 0.9 {
                    sub3([1.0, 0.0, 0.0], scale3(e_n, e_n[0]))
                } else {
                    sub3([0.0, 1.0, 0.0], scale3(e_n, e_n[1]))
                };
            }
            let e_u = scale3(u_cand, norm3(u_cand).recip());
            let e_v = cross3(e_n, e_u);
            let rel = sub3(p, c);
            dot3(rel, e_u).abs() <= 0.5 * width_mm + 1e-6
                && dot3(rel, e_v).abs() <= 0.5 * height_mm + 1e-6
        }
    }
}

fn summarize_triangles_planarity(
    mesh: &TetMesh,
    triangles: &[[usize; 3]],
    all_surfaces_planar: Option<bool>,
) -> (bool, Option<[f64; 3]>) {
    if triangles.is_empty() {
        return (all_surfaces_planar.unwrap_or(false), None);
    }
    let mut n_sum = [0.0_f64; 3];
    let mut unit_normals = Vec::with_capacity(triangles.len());
    for &[i0, i1, i2] in triangles {
        let e1 = sub3(mesh.nodes[i1], mesh.nodes[i0]);
        let e2 = sub3(mesh.nodes[i2], mesh.nodes[i0]);
        let c = cross3(e1, e2);
        let len = norm3(c);
        if len > 1e-18 && len.is_finite() {
            n_sum = add3(n_sum, c);
            unit_normals.push(scale3(c, len.recip()));
        }
    }
    let sum_len = norm3(n_sum);
    if !sum_len.is_finite() || sum_len <= 1e-18 {
        return (false, None);
    }
    let avg = scale3(n_sum, sum_len.recip());
    let normals_agree = unit_normals.iter().all(|&n| dot3(n, avg) >= 0.999);
    let is_planar = all_surfaces_planar.unwrap_or(true) && normals_agree;
    (is_planar, Some(avg))
}

/// Resolves a [`TargetGeometry`] against `mesh` (with optional `imprint` and `model`).
pub(crate) fn resolve_target_geometry(
    mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    model: Option<&BrepModel>,
    target: &TargetGeometry,
) -> Result<ResolvedTarget, SimError> {
    match target {
        TargetGeometry::Faces(fids) => {
            if fids.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Faces cannot be empty".to_string(),
                ));
            }
            let mut nodes = BTreeSet::new();
            let mut triangles = Vec::new();
            let mut subface_ids = Vec::new();
            for &fid in fids {
                if let Some(imp) = imprint {
                    subface_ids.extend(imp.subfaces_for_face(fid));
                } else {
                    subface_ids.push(fid);
                }
            }
            let mut all_planar_opt: Option<bool> = Some(true);
            for &sfid in &subface_ids {
                if let Some(f_nodes) = mesh.boundary_face_nodes.get(&sfid) {
                    nodes.extend(f_nodes.iter().copied());
                }
                triangles.extend(mesh.boundary_triangles_for_face(sfid));
                let surf_planar = imprint
                    .and_then(|imp| imp.face_surfaces.get(&sfid).map(|(s, _)| s))
                    .or_else(|| model.and_then(|m| m.faces.get(sfid).map(|f| &f.surface)))
                    .map(|s| matches!(s, Surface::Plane { .. }));
                match (all_planar_opt, surf_planar) {
                    (Some(prev), Some(curr)) => all_planar_opt = Some(prev && curr),
                    (_, None) => all_planar_opt = None,
                    _ => {}
                }
            }
            if nodes.is_empty() || triangles.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Faces resolved to zero mesh triangles or nodes".to_string(),
                ));
            }
            let (is_planar, average_normal) =
                summarize_triangles_planarity(mesh, &triangles, all_planar_opt);
            Ok(ResolvedTarget {
                nodes,
                triangles,
                is_planar,
                average_normal,
                ..ResolvedTarget::default()
            })
        }
        TargetGeometry::Edges(eids) => {
            if eids.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Edges cannot be empty".to_string(),
                ));
            }
            let mut nodes = BTreeSet::new();
            let mut edge_segments = Vec::new();
            for &eid in eids {
                if let Some(e_nodes) = mesh.boundary_edge_nodes.get(&eid) {
                    nodes.extend(e_nodes.iter().copied());
                }
                if let Some(segs) = mesh.boundary_edge_segs.get(&eid) {
                    edge_segments.extend_from_slice(segs);
                }
            }
            if nodes.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Edges resolved to zero mesh nodes".to_string(),
                ));
            }
            Ok(ResolvedTarget {
                nodes,
                edge_segments,
                ..ResolvedTarget::default()
            })
        }
        TargetGeometry::Vertices(vids) => {
            if vids.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Vertices cannot be empty".to_string(),
                ));
            }
            let mut nodes = BTreeSet::new();
            for &vid in vids {
                let &ni = mesh.vertex_nodes.get(&vid).ok_or_else(|| {
                    SimError::InvalidParameter(format!(
                        "TargetGeometry::Vertices missing vertex {vid:?} in mesh provenance"
                    ))
                })?;
                nodes.insert(ni);
            }
            Ok(ResolvedTarget {
                nodes,
                ..ResolvedTarget::default()
            })
        }
        TargetGeometry::CircularPatch { .. } | TargetGeometry::RectPatch { .. } => {
            let region = target.localized_region().ok_or_else(|| {
                SimError::InvalidParameter("expected localized patch region".to_string())
            })?;
            region.validate()?;
            let host = region.host_face();
            let mut nodes = BTreeSet::new();
            let mut triangles = Vec::new();

            if let Some(imp) = imprint
                && let Some(r_idx) = imp.find_region_index(&region)
            {
                if let Some(r_tris) = imp.region_tris.get(&r_idx) {
                    triangles.extend_from_slice(r_tris);
                }
                if let Some(r_nodes) = imp.region_nodes.get(&r_idx) {
                    nodes.extend(r_nodes.iter().copied());
                }
            }

            if triangles.is_empty() {
                let subfaces =
                    imprint.map_or_else(|| vec![host], |imp| imp.subfaces_for_face(host));
                let mids = mesh.edge_midside_lookup();
                for sfid in subfaces {
                    let surf = imprint
                        .and_then(|imp| imp.face_surfaces.get(&sfid).map(|(s, _)| s))
                        .or_else(|| model.and_then(|m| m.faces.get(sfid).map(|f| &f.surface)));
                    let sf_tris = mesh.boundary_triangles_for_face(sfid);
                    let (_, avg_n) = summarize_triangles_planarity(mesh, &sf_tris, None);
                    let fallback_n = avg_n.unwrap_or([0.0, 0.0, 1.0]);
                    for tri in sf_tris {
                        let p0 = mesh.nodes[tri[0]];
                        let p1 = mesh.nodes[tri[1]];
                        let p2 = mesh.nodes[tri[2]];
                        let centroid = [
                            (p0[0] + p1[0] + p2[0]) / 3.0,
                            (p0[1] + p1[1] + p2[1]) / 3.0,
                            (p0[2] + p1[2] + p2[2]) / 3.0,
                        ];
                        if check_point_in_patch_on_mesh(&region, surf, centroid, fallback_n) {
                            triangles.push(tri);
                            nodes.extend(tri);
                            if matches!(
                                mesh.order,
                                ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
                            ) {
                                for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                                    if let Some(&mid) = mids.get(&sorted_edge_key(e.0, e.1)) {
                                        nodes.insert(mid);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if nodes.is_empty() || triangles.is_empty() {
                return Err(SimError::InvalidParameter(
                    "localized patch target resolved to zero mesh triangles or nodes".to_string(),
                ));
            }
            let (is_planar, average_normal) = summarize_triangles_planarity(mesh, &triangles, None);
            Ok(ResolvedTarget {
                nodes,
                triangles,
                is_planar,
                average_normal,
                ..ResolvedTarget::default()
            })
        }
        TargetGeometry::Point { pos_mm } => {
            if !pos_mm.iter().all(|v| v.is_finite()) {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::Point coordinates must be finite".to_string(),
                ));
            }
            if mesh.nodes.is_empty() {
                return Err(SimError::MeshQuality(
                    "mesh contains zero nodes".to_string(),
                ));
            }
            let mut best_idx = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (ni, &p) in mesh.nodes.iter().enumerate() {
                let d2 = norm_sq3(sub3(p, *pos_mm));
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = ni;
                }
            }
            Ok(ResolvedTarget {
                nodes: BTreeSet::from([best_idx]),
                ..ResolvedTarget::default()
            })
        }
        TargetGeometry::AllBodies => Ok(ResolvedTarget {
            nodes: (0..mesh.nodes.len()).collect(),
            ..ResolvedTarget::default()
        }),
        TargetGeometry::MeshRegion { nodes, triangles } => {
            if nodes.is_empty() && triangles.is_empty() {
                return Err(SimError::InvalidParameter(
                    "TargetGeometry::MeshRegion cannot be empty".to_string(),
                ));
            }
            let mut all_nodes = nodes.clone();
            for tri in triangles {
                all_nodes.extend(tri.iter().copied());
            }
            let (is_planar, average_normal) = summarize_triangles_planarity(mesh, triangles, None);
            Ok(ResolvedTarget {
                nodes: all_nodes,
                triangles: triangles.clone(),
                is_planar,
                average_normal,
                ..ResolvedTarget::default()
            })
        }
    }
}

/// Computes area-weighted unit surface normals per node across `triangles`.
pub(crate) fn compute_nodal_normals_from_triangles(
    mesh: &TetMesh,
    triangles: &[[usize; 3]],
) -> BTreeMap<usize, [f64; 3]> {
    let mids = mesh.edge_midside_lookup();
    let mut accum: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    let is_tet10 = matches!(
        mesh.order,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
    );
    for &tri in triangles {
        let n = cross3(
            sub3(mesh.nodes[tri[1]], mesh.nodes[tri[0]]),
            sub3(mesh.nodes[tri[2]], mesh.nodes[tri[0]]),
        );
        for &vi in &tri {
            let entry = accum.entry(vi).or_insert([0.0; 3]);
            *entry = add3(*entry, n);
        }
        if is_tet10 {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                if let Some(&mid) = mids.get(&sorted_edge_key(a, b)) {
                    let entry = accum.entry(mid).or_insert([0.0; 3]);
                    *entry = add3(*entry, n);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (ni, n_vec) in accum {
        let len = norm3(n_vec);
        if len > 1e-18 && len.is_finite() {
            out.insert(ni, scale3(n_vec, len.recip()));
        }
    }
    out
}

/// Builds an orthonormal `[e1, e2, e3]` rotation basis from `LoadCsys::LocalCartesian` axes.
pub(crate) fn cartesian_basis_from_csys(csys: LoadCsys) -> Result<[[f64; 3]; 3], SimError> {
    match csys {
        LoadCsys::Global => Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        LoadCsys::LocalCartesian { x_axis, z_axis, .. } => {
            if !x_axis.iter().all(|v| v.is_finite()) || !z_axis.iter().all(|v| v.is_finite()) {
                return Err(SimError::InvalidParameter(
                    "LocalCartesian axes must be finite".to_string(),
                ));
            }
            let x_len = norm3(x_axis);
            if x_len <= 1e-15 {
                return Err(SimError::InvalidParameter(
                    "LocalCartesian x_axis cannot be zero".to_string(),
                ));
            }
            let e1 = scale3(x_axis, x_len.recip());
            let z_orth = sub3(z_axis, scale3(e1, dot3(z_axis, e1)));
            let z_len = norm3(z_orth);
            if z_len <= 1e-12 {
                return Err(SimError::InvalidParameter(
                    "LocalCartesian z_axis is collinear with x_axis".to_string(),
                ));
            }
            let e3 = scale3(z_orth, z_len.recip());
            let e2 = cross3(e3, e1);
            Ok([e1, e2, e3])
        }
        LoadCsys::Cylindrical { .. } => Err(SimError::InvalidParameter(
            "expected Cartesian coordinate system".to_string(),
        )),
    }
}
