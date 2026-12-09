//! Boundary-condition validation and structural DOF partitioning.

use super::types::DirichletBc;
use crate::error::{SimError, norm3, scale3, sub3};
use crate::mesher::{ElementOrder, TetMesh};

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
