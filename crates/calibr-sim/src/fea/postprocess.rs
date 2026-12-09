//! Reaction equilibrium, factor of safety, and stress probing.

use super::assembly::{assemble_tet_stiffness_csr, von_mises_stress};
use super::bc::{collect_dirichlet_maps, partition_structural_dofs};
use super::loads::assemble_structural_loads;
use super::types::{
    DirichletBc, IsotropicMaterial, NodalLoad, ReactionEquilibriumReport, StaticFeaResult,
    StressProbeResult, SurfaceTraction,
};
use crate::error::{CsrMatrix, SimError, add3, check_finite_slice, cross3, norm3, sub3};
use crate::mesher::{TetMesh, tet_det4};

/// Evaluates global force equilibrium, moment equilibrium about `moment_origin_mm`, and free-DOF
/// residual norm for a solved structural FEA state.
pub fn compute_reaction_equilibrium(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    result: &StaticFeaResult,
    moment_origin_mm: [f64; 3],
) -> Result<ReactionEquilibriumReport, SimError> {
    if !moment_origin_mm.iter().all(|v| v.is_finite()) {
        return Err(SimError::InvalidParameter(
            "moment_origin_mm must contain finite coordinates".to_string(),
        ));
    }
    let n_nodes = mesh.nodes.len();
    if result.displacements_mm.len() != n_nodes {
        return Err(SimError::InvalidParameter(format!(
            "StaticFeaResult displacements length ({}) does not match mesh node count ({n_nodes})",
            result.displacements_mm.len()
        )));
    }
    for (ni, d) in result.displacements_mm.iter().enumerate() {
        if !d.iter().all(|v| v.is_finite()) {
            return Err(SimError::InvalidParameter(format!(
                "StaticFeaResult displacement at node {ni} contains non-finite value"
            )));
        }
    }

    let k_global = assemble_tet_stiffness_csr(mesh, material)?;
    let f_global = assemble_structural_loads(mesh, loads, tractions)?;

    let mut full_u = Vec::with_capacity(n_nodes * 3);
    for d in &result.displacements_mm {
        full_u.extend_from_slice(d);
    }

    compute_reaction_equilibrium_from_stiffness(
        &k_global,
        mesh,
        bcs,
        &f_global,
        &full_u,
        moment_origin_mm,
    )
}

fn compute_reaction_equilibrium_from_stiffness(
    k_global: &CsrMatrix,
    mesh: &TetMesh,
    bcs: &[DirichletBc],
    f_global: &[f64],
    full_u: &[f64],
    moment_origin_mm: [f64; 3],
) -> Result<ReactionEquilibriumReport, SimError> {
    if !moment_origin_mm.iter().all(|v| v.is_finite()) {
        return Err(SimError::InvalidParameter(
            "moment_origin_mm must contain finite coordinates".to_string(),
        ));
    }
    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    if k_global.n_rows != n_dof
        || k_global.n_cols != n_dof
        || f_global.len() != n_dof
        || full_u.len() != n_dof
    {
        return Err(SimError::InvalidParameter(format!(
            "equilibrium dimension mismatch: expected {n_dof} DOFs (K={}x{}, f={}, u={})",
            k_global.n_rows,
            k_global.n_cols,
            f_global.len(),
            full_u.len()
        )));
    }
    check_finite_slice(f_global, "applied load vector")?;
    check_finite_slice(full_u, "displacement vector")?;
    for bc in bcs {
        if !bc.prescribed_mm.iter().all(|v| v.is_finite()) {
            return Err(SimError::InvalidParameter(
                "DirichletBc prescribed_mm contains non-finite value".to_string(),
            ));
        }
    }

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, _) = partition_structural_dofs(&fixed_mask, &prescribed_vals);
    let (reaction_forces_n, net_reaction_force_n, net_applied_force_n, force_imbalance_n) =
        recover_nodal_reactions(k_global, f_global, full_u, &cons_dofs, n_nodes);

    let mut ku = vec![0.0_f64; n_dof];
    k_global.matvec(full_u, &mut ku)?;
    let free_res_sq: f64 = free_dofs
        .iter()
        .map(|&g| (ku[g] - f_global[g]) * (ku[g] - f_global[g]))
        .sum();
    let free_dof_residual_norm = free_res_sq.sqrt();

    let mut net_applied_moment_nmm = [0.0_f64; 3];
    let mut net_reaction_moment_nmm = [0.0_f64; 3];
    let mut force_l1 = 0.0_f64;
    let mut react_l1 = 0.0_f64;
    let mut moment_l1 = 0.0_f64;
    let mut react_moment_l1 = 0.0_f64;

    for (ni, (&pos_mm, &r_node)) in mesh.nodes.iter().zip(reaction_forces_n.iter()).enumerate() {
        let r_arm = sub3(pos_mm, moment_origin_mm);
        let f_node = [f_global[3 * ni], f_global[3 * ni + 1], f_global[3 * ni + 2]];
        let m_app = cross3(r_arm, f_node);
        let m_react = cross3(r_arm, r_node);

        net_applied_moment_nmm = add3(net_applied_moment_nmm, m_app);
        net_reaction_moment_nmm = add3(net_reaction_moment_nmm, m_react);

        force_l1 += norm3(f_node);
        react_l1 += norm3(r_node);
        moment_l1 += norm3(m_app);
        react_moment_l1 += norm3(m_react);
    }

    let moment_imbalance_nmm = norm3(add3(net_applied_moment_nmm, net_reaction_moment_nmm));
    let force_scale = force_l1.max(react_l1);
    let moment_scale = moment_l1.max(react_moment_l1);
    let relative_force_imbalance = if force_scale > 0.0 {
        force_imbalance_n / force_scale
    } else {
        0.0
    };
    let relative_moment_imbalance = if moment_scale > 0.0 {
        moment_imbalance_nmm / moment_scale
    } else {
        0.0
    };

    Ok(ReactionEquilibriumReport {
        reaction_forces_n,
        net_applied_force_n,
        net_reaction_force_n,
        net_applied_moment_nmm,
        net_reaction_moment_nmm,
        force_imbalance_n,
        moment_imbalance_nmm,
        relative_force_imbalance,
        relative_moment_imbalance,
        free_dof_residual_norm,
    })
}

/// Computes exact nodal reaction forces `r_c = K_cc u_c + K_cf u_f - f_c` on all constrained DOFs,
/// returning `(reaction_forces_n, total_reaction_n, total_applied_load_n, reaction_balance_residual_n)`.
fn recover_nodal_reactions(
    k_global: &CsrMatrix,
    f_global: &[f64],
    full_u: &[f64],
    cons_dofs: &[usize],
    n_nodes: usize,
) -> (Vec<[f64; 3]>, [f64; 3], [f64; 3], f64) {
    let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
    let mut total_reaction_n = [0.0_f64; 3];

    for &g_row in cons_dofs {
        let start = k_global.row_ptr[g_row];
        let end = k_global.row_ptr[g_row + 1];
        let mut ku_row = 0.0_f64;
        for idx in start..end {
            ku_row += k_global.values[idx] * full_u[k_global.col_idx[idx]];
        }
        let r_val = ku_row - f_global[g_row];
        let node = g_row / 3;
        let axis = g_row % 3;
        reaction_forces_n[node][axis] = r_val;
        total_reaction_n[axis] += r_val;
    }

    let mut total_applied_load_n = [0.0_f64; 3];
    for ni in 0..n_nodes {
        total_applied_load_n[0] += f_global[3 * ni];
        total_applied_load_n[1] += f_global[3 * ni + 1];
        total_applied_load_n[2] += f_global[3 * ni + 2];
    }

    let reaction_balance_residual_n = norm3(add3(total_applied_load_n, total_reaction_n));
    (
        reaction_forces_n,
        total_reaction_n,
        total_applied_load_n,
        reaction_balance_residual_n,
    )
}

const MAX_FACTOR_OF_SAFETY: f64 = 99.9;

#[inline]
fn factor_of_safety_from_vm(vm_mpa: f64, yield_strength_mpa: f64) -> f64 {
    if !yield_strength_mpa.is_finite() || yield_strength_mpa <= 0.0 || !vm_mpa.is_finite() {
        return 0.0;
    }
    if vm_mpa <= 1e-12 {
        return MAX_FACTOR_OF_SAFETY;
    }
    (yield_strength_mpa / vm_mpa).min(MAX_FACTOR_OF_SAFETY)
}

/// Computes per-node Von Mises Factor of Safety (`yield_strength_mpa / sigma_vm`, clamped to
/// `99.9` at zero stress) and returns `(nodal_fos, min_fos)`.
#[must_use]
pub fn compute_nodal_fos(result: &StaticFeaResult, yield_strength_mpa: f64) -> (Vec<f64>, f64) {
    if result.nodal_stress_mpa.is_empty() {
        return (Vec::new(), MAX_FACTOR_OF_SAFETY);
    }
    let mut nodal_fos = Vec::with_capacity(result.nodal_stress_mpa.len());
    let mut min_fos = f64::INFINITY;
    for &sigma in &result.nodal_stress_mpa {
        let fos = factor_of_safety_from_vm(von_mises_stress(sigma), yield_strength_mpa);
        min_fos = min_fos.min(fos);
        nodal_fos.push(fos);
    }
    (nodal_fos, min_fos)
}

fn interpolate_tet_probe(
    mesh: &TetMesh,
    result: &StaticFeaResult,
    element_index: usize,
    l: [f64; 4],
    point_mm: [f64; 3],
    yield_strength_mpa: Option<f64>,
) -> StressProbeResult {
    let elem = &mesh.elements[element_index];
    let mut displacement_mm = [0.0_f64; 3];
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
        for (a, &w) in n10.iter().enumerate() {
            let u = result.displacements_mm[elem[a]];
            displacement_mm[0] += w * u[0];
            displacement_mm[1] += w * u[1];
            displacement_mm[2] += w * u[2];
        }
    } else {
        for (a, &w) in l.iter().enumerate() {
            let u = result.displacements_mm[elem[a]];
            displacement_mm[0] += w * u[0];
            displacement_mm[1] += w * u[1];
            displacement_mm[2] += w * u[2];
        }
    }

    let mut stress = [0.0_f64; 6];
    for (a, &w) in l.iter().enumerate() {
        let s = result.nodal_stress_mpa[elem[a]];
        for k in 0..6 {
            stress[k] += w * s[k];
        }
    }
    let von_mises_mpa = von_mises_stress(stress);
    let displacement_mag_mm = norm3(displacement_mm);
    let factor_of_safety = yield_strength_mpa.map(|sy| factor_of_safety_from_vm(von_mises_mpa, sy));

    StressProbeResult {
        point_mm,
        element_index,
        von_mises_mpa,
        displacement_mm,
        displacement_mag_mm,
        factor_of_safety,
    }
}

/// Probes interpolated stress, displacement, and optional Factor of Safety at a 3D point using
/// exact tetrahedral barycentric coordinates (tolerance `1e-5`), falling back to the nearest
/// tetrahedron centroid within the characteristic element edge length for tessellated surface picks.
#[must_use]
pub fn probe_point_stress(
    mesh: &TetMesh,
    result: &StaticFeaResult,
    point_mm: [f64; 3],
    yield_strength_mpa: Option<f64>,
) -> Option<StressProbeResult> {
    if mesh.elements.is_empty()
        || mesh.nodes.is_empty()
        || result.displacements_mm.len() != mesh.nodes.len()
        || result.nodal_stress_mpa.len() != mesh.nodes.len()
        || !point_mm.iter().all(|v| v.is_finite())
    {
        return None;
    }

    const BARY_TOL: f64 = 1e-5;
    let mut best_contained: Option<(usize, [f64; 4], f64)> = None;
    let mut nearest_fallback: Option<(usize, [f64; 4], f64, f64)> = None;

    for (ei, elem) in mesh.elements.iter().enumerate() {
        if elem.len() < 4 || elem.iter().any(|&ni| ni >= mesh.nodes.len()) {
            continue;
        }
        let v0 = mesh.nodes[elem[0]];
        let v1 = mesh.nodes[elem[1]];
        let v2 = mesh.nodes[elem[2]];
        let v3 = mesh.nodes[elem[3]];
        let det6 = tet_det4(v0, v1, v2, v3);
        if !det6.is_finite() || det6.abs() <= 1e-30 {
            continue;
        }
        let inv_det = det6.recip();
        let l = [
            tet_det4(point_mm, v1, v2, v3) * inv_det,
            tet_det4(v0, point_mm, v2, v3) * inv_det,
            tet_det4(v0, v1, point_mm, v3) * inv_det,
            tet_det4(v0, v1, v2, point_mm) * inv_det,
        ];
        if !l.iter().all(|v| v.is_finite()) {
            continue;
        }

        let min_l = l[0].min(l[1]).min(l[2]).min(l[3]);
        if min_l >= -BARY_TOL {
            let replace = best_contained.is_none_or(|(_, _, prev_min)| min_l > prev_min);
            if replace {
                best_contained = Some((ei, l, min_l));
            }
            continue;
        }

        let centroid = [
            0.25 * (v0[0] + v1[0] + v2[0] + v3[0]),
            0.25 * (v0[1] + v1[1] + v2[1] + v3[1]),
            0.25 * (v0[2] + v1[2] + v2[2] + v3[2]),
        ];
        let dist = norm3(sub3(point_mm, centroid));
        let replace = nearest_fallback.is_none_or(|(_, _, prev_d, _)| dist < prev_d);
        if replace {
            let max_edge = norm3(sub3(v1, v0))
                .max(norm3(sub3(v2, v0)))
                .max(norm3(sub3(v3, v0)))
                .max(norm3(sub3(v2, v1)))
                .max(norm3(sub3(v3, v1)))
                .max(norm3(sub3(v3, v2)));
            nearest_fallback = Some((ei, l, dist, max_edge));
        }
    }

    if let Some((ei, l, _)) = best_contained {
        return Some(interpolate_tet_probe(
            mesh,
            result,
            ei,
            l,
            point_mm,
            yield_strength_mpa,
        ));
    }

    let (ei, raw_l, dist, target_edge_mm) = nearest_fallback?;
    if dist > target_edge_mm {
        return None;
    }

    let mut clamped = [
        raw_l[0].max(0.0),
        raw_l[1].max(0.0),
        raw_l[2].max(0.0),
        raw_l[3].max(0.0),
    ];
    let sum: f64 = clamped.iter().sum();
    if sum > 1e-12 {
        let inv = sum.recip();
        for c in &mut clamped {
            *c *= inv;
        }
    } else {
        clamped = [0.25, 0.25, 0.25, 0.25];
    }

    Some(interpolate_tet_probe(
        mesh,
        result,
        ei,
        clamped,
        point_mm,
        yield_strength_mpa,
    ))
}
