//! Structural load assembly and the torque, bearing, and centrifugal load builders.

use std::collections::BTreeMap;

use super::bc::cartesian_basis_from_csys;
use super::types::{LoadCsys, NodalLoad, SurfaceTraction};
use crate::error::{SimError, add3, cross3, dot3, norm_sq3, norm3, scale3, sub3};
use crate::femr_bridge::{self, sim_error};
use crate::mesher::{ElementOrder, TetMesh, sorted_edge_key, tet_det4};

pub(super) fn assemble_structural_loads(
    mesh: &TetMesh,
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
) -> Result<Vec<f64>, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut f_global = vec![0.0_f64; n_nodes * 3];

    for load in loads {
        if load.node >= n_nodes {
            return Err(SimError::InvalidParameter(format!(
                "NodalLoad references node {} >= {n_nodes}",
                load.node
            )));
        }
        for d in 0..3 {
            if !load.force_n[d].is_finite() {
                return Err(SimError::InvalidParameter(
                    "NodalLoad contains non-finite force".to_string(),
                ));
            }
            f_global[3 * load.node + d] += load.force_n[d];
        }
    }

    let mids = mesh.edge_midside_lookup();
    for traction in tractions {
        for &c in &traction.traction_mpa {
            if !c.is_finite() {
                return Err(SimError::InvalidParameter(
                    "SurfaceTraction contains non-finite traction".to_string(),
                ));
            }
        }
        for &tri in &traction.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(SimError::InvalidParameter(
                    "SurfaceTraction triangle references out-of-range node".to_string(),
                ));
            }
            integrate_surface_triangle_load(
                mesh,
                &mids,
                tri,
                traction.traction_mpa,
                3,
                &mut f_global,
            )?;
        }
    }
    Ok(f_global)
}

fn integrate_surface_triangle_load(
    mesh: &TetMesh,
    mids: &BTreeMap<(usize, usize), usize>,
    tri: [usize; 3],
    vec_val: [f64; 3],
    dofs_per_node: usize,
    rhs: &mut [f64],
) -> Result<(), SimError> {
    let p0 = mesh.nodes[tri[0]];
    let p1 = mesh.nodes[tri[1]];
    let p2 = mesh.nodes[tri[2]];

    if let (
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved,
        Some(&m01),
        Some(&m12),
        Some(&m20),
    ) = (
        mesh.order,
        mids.get(&sorted_edge_key(tri[0], tri[1])),
        mids.get(&sorted_edge_key(tri[1], tri[2])),
        mids.get(&sorted_edge_key(tri[2], tri[0])),
    ) {
        let nodes6 = [tri[0], tri[1], tri[2], m01, m12, m20];
        let x6 = [
            mesh.nodes[nodes6[0]],
            mesh.nodes[nodes6[1]],
            mesh.nodes[nodes6[2]],
            mesh.nodes[nodes6[3]],
            mesh.nodes[nodes6[4]],
            mesh.nodes[nodes6[5]],
        ];

        // 3x3 Duffy Gauss-Legendre rule over reference triangle (0,0)-(1,0)-(0,1) (exact degree 5).
        let s35 = (3.0_f64 / 5.0).sqrt();
        let gl_x = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
        let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

        for (&u, &wu) in gl_x.iter().zip(gl_w.iter()) {
            let xi = 1.0 - u;
            for (&v, &wv) in gl_x.iter().zip(gl_w.iter()) {
                let eta = u * v;
                let zeta = u * (1.0 - v);
                let l = [zeta, xi, eta];
                let phi = [
                    l[0] * (2.0 * l[0] - 1.0),
                    l[1] * (2.0 * l[1] - 1.0),
                    l[2] * (2.0 * l[2] - 1.0),
                    4.0 * l[0] * l[1],
                    4.0 * l[1] * l[2],
                    4.0 * l[2] * l[0],
                ];
                let dphi_dxi = [
                    -(4.0 * l[0] - 1.0),
                    4.0 * l[1] - 1.0,
                    0.0,
                    4.0 * (l[0] - l[1]),
                    4.0 * l[2],
                    -4.0 * l[2],
                ];
                let dphi_deta = [
                    -(4.0 * l[0] - 1.0),
                    0.0,
                    4.0 * l[2] - 1.0,
                    -4.0 * l[1],
                    4.0 * l[1],
                    4.0 * (l[0] - l[2]),
                ];

                let mut t_xi = [0.0_f64; 3];
                let mut t_eta = [0.0_f64; 3];
                for a in 0..6 {
                    for d in 0..3 {
                        t_xi[d] += x6[a][d] * dphi_dxi[a];
                        t_eta[d] += x6[a][d] * dphi_deta[a];
                    }
                }
                let da = norm3(cross3(t_xi, t_eta)) * (wu * wv * u);
                for a in 0..6 {
                    let w = da * phi[a];
                    let base = nodes6[a] * dofs_per_node;
                    for d in 0..dofs_per_node {
                        rhs[base + d] += w * vec_val[d];
                    }
                }
            }
        }
        return Ok(());
    }

    let area = 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
    let w = area / 3.0;
    for &ni in &tri {
        let base = ni * dofs_per_node;
        for d in 0..dofs_per_node {
            rhs[base + d] += w * vec_val[d];
        }
    }
    Ok(())
}

/// Builds statically equivalent tangential nodal forces (`N`) about `(axis_origin_mm, axis_dir)`
/// proportional to each node's lever arm so the net torque about the axis equals
/// `total_torque_nm` (`N*m`) and the net force is zero.
#[must_use]
pub fn build_torque_nodal_loads(
    mesh: &TetMesh,
    node_indices: &[usize],
    axis_origin_mm: [f64; 3],
    axis_dir: [f64; 3],
    total_torque_nm: f64,
) -> Vec<NodalLoad> {
    femr_bridge::calibr_nodal_loads(femr::solver::build_torque_nodal_loads(
        &femr_bridge::femr_node_cloud(mesh),
        node_indices,
        femr_bridge::point_m(axis_origin_mm),
        axis_dir,
        total_torque_nm,
    ))
}

/// Builds a sinusoidal compressive half-cylinder bearing load distribution `p(theta) ~ cos(theta)`
/// on nodes with `cos(theta) > 0` whose resultant along `load_dir` equals `total_force_n` (`N`).
#[must_use]
pub fn build_bearing_nodal_loads(
    mesh: &TetMesh,
    node_indices: &[usize],
    axis_origin_mm: [f64; 3],
    axis_dir: [f64; 3],
    load_dir: [f64; 3],
    total_force_n: f64,
) -> Vec<NodalLoad> {
    femr_bridge::calibr_nodal_loads(femr::solver::build_bearing_nodal_loads(
        &femr_bridge::femr_node_cloud(mesh),
        node_indices,
        femr_bridge::point_m(axis_origin_mm),
        axis_dir,
        load_dir,
        total_force_n,
    ))
}

/// Integrates consistent nodal centrifugal body forces `rho * omega^2 * r_perp` (in Newtons) over
/// every element rotating about `(axis_origin_mm, axis_dir)` at angular speed `omega_rad_s`.
///
/// Loads are returned in ascending node order; nodes with zero force are omitted.
pub fn build_centrifugal_nodal_loads(
    mesh: &TetMesh,
    density_kg_m3: f64,
    axis_origin_mm: [f64; 3],
    axis_dir: [f64; 3],
    omega_rad_s: f64,
) -> Result<Vec<NodalLoad>, SimError> {
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let loads = femr::solver::build_centrifugal_nodal_loads(
        &femr_mesh,
        density_kg_m3,
        femr_bridge::point_m(axis_origin_mm),
        axis_dir,
        omega_rad_s,
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::calibr_nodal_loads(loads))
}

/// Evaluates a vector `vec_local` in `csys` at 3D point `pos_mm` in global coordinates.
pub(crate) fn transform_vector_csys(
    csys: LoadCsys,
    pos_mm: [f64; 3],
    vec_local: [f64; 3],
) -> Result<[f64; 3], SimError> {
    if !vec_local.iter().all(|v| v.is_finite()) {
        return Err(SimError::InvalidParameter(
            "force/load vector contains non-finite component".to_string(),
        ));
    }
    match csys {
        LoadCsys::Global => Ok(vec_local),
        LoadCsys::LocalCartesian { .. } => {
            let [e1, e2, e3] = cartesian_basis_from_csys(csys)?;
            Ok(add3(
                add3(scale3(e1, vec_local[0]), scale3(e2, vec_local[1])),
                scale3(e3, vec_local[2]),
            ))
        }
        LoadCsys::Cylindrical {
            origin_mm,
            axis_dir,
        } => {
            let ax_len = norm3(axis_dir);
            if !ax_len.is_finite() || ax_len <= 1e-15 {
                return Err(SimError::InvalidParameter(
                    "Cylindrical axis_dir cannot be zero".to_string(),
                ));
            }
            let e_z = scale3(axis_dir, ax_len.recip());
            let rel = sub3(pos_mm, origin_mm);
            let r_perp = sub3(rel, scale3(e_z, dot3(rel, e_z)));
            let r_len = norm3(r_perp);
            if r_len <= 1e-12 {
                // Point lies on cylinder axis: radial/tangential degenerate to axial only.
                return Ok(scale3(e_z, vec_local[2]));
            }
            let e_r = scale3(r_perp, r_len.recip());
            let e_theta = cross3(e_z, e_r);
            Ok(add3(
                add3(scale3(e_r, vec_local[0]), scale3(e_theta, vec_local[1])),
                scale3(e_z, vec_local[2]),
            ))
        }
    }
}

/// Computes total surface area in `mm^2` over corner triangles using `Tri6` quadrature on
/// `Tet10` meshes and linear triangle area on `Tet4` meshes.
pub(crate) fn surface_area_mm2(mesh: &TetMesh, triangles: &[[usize; 3]]) -> Result<f64, SimError> {
    let mids = mesh.edge_midside_lookup();
    let is_tet10 = matches!(
        mesh.order,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
    );
    let s35 = (3.0_f64 / 5.0).sqrt();
    let gl_x = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
    let gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

    let mut total = 0.0_f64;
    for &tri in triangles {
        if tri.iter().any(|&n| n >= mesh.nodes.len()) {
            return Err(SimError::InvalidParameter(
                "surface triangle references out-of-range node".to_string(),
            ));
        }
        if is_tet10
            && let (Some(&m01), Some(&m12), Some(&m20)) = (
                mids.get(&sorted_edge_key(tri[0], tri[1])),
                mids.get(&sorted_edge_key(tri[1], tri[2])),
                mids.get(&sorted_edge_key(tri[2], tri[0])),
            )
        {
            let x6 = [
                mesh.nodes[tri[0]],
                mesh.nodes[tri[1]],
                mesh.nodes[tri[2]],
                mesh.nodes[m01],
                mesh.nodes[m12],
                mesh.nodes[m20],
            ];
            for (&u, &wu) in gl_x.iter().zip(gl_w.iter()) {
                let xi = 1.0 - u;
                for (&v, &wv) in gl_x.iter().zip(gl_w.iter()) {
                    let eta = u * v;
                    let zeta = u * (1.0 - v);
                    let l = [zeta, xi, eta];
                    let dphi_dxi = [
                        -(4.0 * l[0] - 1.0),
                        4.0 * l[1] - 1.0,
                        0.0,
                        4.0 * (l[0] - l[1]),
                        4.0 * l[2],
                        -4.0 * l[2],
                    ];
                    let dphi_deta = [
                        -(4.0 * l[0] - 1.0),
                        0.0,
                        4.0 * l[2] - 1.0,
                        -4.0 * l[1],
                        4.0 * l[1],
                        4.0 * (l[0] - l[2]),
                    ];
                    let mut t_xi = [0.0_f64; 3];
                    let mut t_eta = [0.0_f64; 3];
                    for a in 0..6 {
                        for d in 0..3 {
                            t_xi[d] += x6[a][d] * dphi_dxi[a];
                            t_eta[d] += x6[a][d] * dphi_deta[a];
                        }
                    }
                    total += norm3(cross3(t_xi, t_eta)) * (wu * wv * u);
                }
            }
        } else {
            let p0 = mesh.nodes[tri[0]];
            let p1 = mesh.nodes[tri[1]];
            let p2 = mesh.nodes[tri[2]];
            total += 0.5 * norm3(cross3(sub3(p1, p0), sub3(p2, p0)));
        }
    }
    Ok(total)
}

/// Distributes a concentrated 3D point force `force_n` at `pos_mm` onto the containing (or
/// nearest) tetrahedral element's nodes via `Tet4`/`Tet10` shape functions, preserving both net
/// force `force_n` and moment `pos_mm x force_n`.
pub(crate) fn build_point_force_nodal_loads(
    mesh: &TetMesh,
    pos_mm: [f64; 3],
    force_n: [f64; 3],
) -> Result<Vec<NodalLoad>, SimError> {
    if !pos_mm.iter().all(|v| v.is_finite()) || !force_n.iter().all(|v| v.is_finite()) {
        return Err(SimError::InvalidParameter(
            "point force position and vector must be finite".to_string(),
        ));
    }
    if mesh.elements.is_empty() || mesh.nodes.is_empty() {
        return Err(SimError::MeshQuality(
            "cannot apply point force on empty mesh".to_string(),
        ));
    }

    const BARY_TOL: f64 = 1e-4;
    let mut best_contained: Option<(usize, [f64; 4], f64)> = None;
    let mut best_nearest: Option<(usize, [f64; 4], f64)> = None;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() < 4 {
            continue;
        }
        let v0 = mesh.nodes[elem[0]];
        let v1 = mesh.nodes[elem[1]];
        let v2 = mesh.nodes[elem[2]];
        let v3 = mesh.nodes[elem[3]];
        let det6 = tet_det4(v0, v1, v2, v3);
        if !det6.is_finite() || det6.abs() <= 1e-24 {
            continue;
        }
        let inv_det = det6.recip();
        let l = [
            tet_det4(pos_mm, v1, v2, v3) * inv_det,
            tet_det4(v0, pos_mm, v2, v3) * inv_det,
            tet_det4(v0, v1, pos_mm, v3) * inv_det,
            tet_det4(v0, v1, v2, pos_mm) * inv_det,
        ];
        if !l.iter().all(|v| v.is_finite()) {
            continue;
        }
        let min_l = l[0].min(l[1]).min(l[2]).min(l[3]);
        if min_l >= -BARY_TOL {
            if best_contained.is_none_or(|(_, _, prev)| min_l > prev) {
                best_contained = Some((ei, l, min_l));
            }
            continue;
        }
        let centroid = [
            0.25 * (v0[0] + v1[0] + v2[0] + v3[0]),
            0.25 * (v0[1] + v1[1] + v2[1] + v3[1]),
            0.25 * (v0[2] + v1[2] + v2[2] + v3[2]),
        ];
        let d2 = norm_sq3(sub3(pos_mm, centroid));
        if best_nearest.is_none_or(|(_, _, prev_d2)| d2 < prev_d2) {
            best_nearest = Some((ei, l, d2));
        }
    }

    let (ei, mut l) = if let Some((ei, l, _)) = best_contained {
        (ei, l)
    } else if let Some((ei, l, _)) = best_nearest {
        (ei, l)
    } else {
        return Err(SimError::MeshQuality(
            "failed to locate tetrahedral element for point force".to_string(),
        ));
    };

    // Clamp tiny negative barycentric tolerance overshoot and renormalize to sum == 1.
    for val in &mut l {
        if *val < 0.0 && *val >= -BARY_TOL {
            *val = 0.0;
        }
    }
    let sum_l: f64 = l.iter().sum();
    if sum_l.abs() > 1e-12 {
        let inv = sum_l.recip();
        for val in &mut l {
            *val *= inv;
        }
    }

    let elem = &mesh.elements[ei];
    let mut out = Vec::with_capacity(elem.len());
    if elem.len() == 10 {
        let n10 = [
            l[0] * (2.0 * l[0] - 1.0),
            l[1] * (2.0 * l[1] - 1.0),
            l[2] * (2.0 * l[2] - 1.0),
            l[3] * (2.0 * l[3] - 1.0),
            4.0 * l[0] * l[1],
            4.0 * l[1] * l[2],
            4.0 * l[2] * l[0],
            4.0 * l[0] * l[3],
            4.0 * l[1] * l[3],
            4.0 * l[2] * l[3],
        ];
        for (&node, &w) in elem.iter().zip(n10.iter()) {
            if w != 0.0 {
                out.push(NodalLoad {
                    node,
                    force_n: scale3(force_n, w),
                });
            }
        }
    } else {
        for (&node, &w) in elem[..4].iter().zip(l.iter()) {
            if w != 0.0 {
                out.push(NodalLoad {
                    node,
                    force_n: scale3(force_n, w),
                });
            }
        }
    }
    Ok(out)
}

/// Distributes a line force along boundary edge segments `[a, b]` consistently (Simpson weights
/// `[1/6, 1/6, 4/6]` for `Tet10`, `[1/2, 1/2]` for `Tet4`).
pub(crate) fn build_edge_force_nodal_loads(
    mesh: &TetMesh,
    edge_segs: &[[usize; 2]],
    vec_n: [f64; 3],
    per_unit_length: bool,
) -> Result<Vec<NodalLoad>, SimError> {
    if edge_segs.is_empty() {
        return Err(SimError::InvalidParameter(
            "edge force requires at least one boundary edge segment".to_string(),
        ));
    }
    let mut total_len = 0.0_f64;
    let mut seg_lens = Vec::with_capacity(edge_segs.len());
    for &[a, b] in edge_segs {
        let len = norm3(sub3(mesh.nodes[b], mesh.nodes[a]));
        total_len += len;
        seg_lens.push(len);
    }
    if total_len <= 1e-15 {
        return Err(SimError::InvalidParameter(
            "target edges have zero total length".to_string(),
        ));
    }
    let q = if per_unit_length {
        vec_n
    } else {
        scale3(vec_n, total_len.recip())
    };
    let mids = mesh.edge_midside_lookup();
    let is_tet10 = matches!(
        mesh.order,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved
    );
    let mut nodal: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for (&[a, b], &len) in edge_segs.iter().zip(seg_lens.iter()) {
        if is_tet10 && let Some(&mid) = mids.get(&sorted_edge_key(a, b)) {
            let fa = scale3(q, len / 6.0);
            let fb = scale3(q, len / 6.0);
            let fm = scale3(q, (4.0 / 6.0) * len);
            for (ni, f) in [(a, fa), (b, fb), (mid, fm)] {
                let e = nodal.entry(ni).or_insert([0.0; 3]);
                *e = add3(*e, f);
            }
        } else {
            let half = scale3(q, 0.5 * len);
            for ni in [a, b] {
                let e = nodal.entry(ni).or_insert([0.0; 3]);
                *e = add3(*e, half);
            }
        }
    }
    Ok(nodal
        .into_iter()
        .map(|(node, force_n)| NodalLoad { node, force_n })
        .collect())
}
