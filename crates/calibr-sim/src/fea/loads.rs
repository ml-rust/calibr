//! Structural load assembly and the torque, bearing, and centrifugal load builders.

use std::collections::BTreeMap;

use super::types::{NodalLoad, SurfaceTraction};
use crate::error::{SimError, cross3, norm3, sub3};
use crate::femr_bridge::{self, sim_error};
use crate::mesher::{ElementOrder, TetMesh, sorted_edge_key};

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
