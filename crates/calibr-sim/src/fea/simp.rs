//! SIMP density-based topology optimization.

use std::collections::BTreeMap;

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::assembly::{
    gather_elem_u, quadratic_form_slice, scatter_element_matrix_csr, tet_element_stiffness,
};
use super::bc::{
    check_geometric_rigid_body_modes, collect_dirichlet_maps, partition_structural_dofs,
    validate_mesh_for_fea,
};
use super::loads::assemble_structural_loads;
use super::solve::solve_partitioned_static;
use super::types::{
    DirichletBc, IsotropicMaterial, NodalLoad, SimpConfig, SimpResult, SurfaceTraction,
};
use crate::error::{CsrBuilder, CsrMatrix, SimError, check_float_dtype, norm3, sub3};
use crate::mesher::TetMesh;

/// Rejects non-finite or out-of-range SIMP configuration values.
fn validate_simp_config(cfg: &SimpConfig) -> Result<(), SimError> {
    if !cfg.volume_fraction.is_finite() || cfg.volume_fraction <= 0.0 || cfg.volume_fraction > 1.0 {
        return Err(SimError::InvalidParameter(format!(
            "SIMP volume_fraction must lie in (0, 1], got {}",
            cfg.volume_fraction
        )));
    }
    if !cfg.penalty.is_finite() || cfg.penalty < 1.0 {
        return Err(SimError::InvalidParameter(format!(
            "SIMP penalty must be >= 1.0, got {}",
            cfg.penalty
        )));
    }
    if !cfg.filter_radius_mm.is_finite() || cfg.filter_radius_mm < 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "SIMP filter_radius_mm must be >= 0.0, got {}",
            cfg.filter_radius_mm
        )));
    }
    if cfg.max_iterations == 0 || !cfg.tol.is_finite() || cfg.tol <= 0.0 {
        return Err(SimError::InvalidParameter(
            "SIMP max_iterations must be >= 1 and tol > 0".to_string(),
        ));
    }
    Ok(())
}

/// Mesh-independent sensitivity filter over precomputed neighbor weights.
fn apply_sensitivity_filter(
    dc_filtered: &mut [f64],
    filter_weights: &[Vec<(usize, f64)>],
    rho: &[f64],
    dc: &[f64],
) {
    for (i, dst) in dc_filtered.iter_mut().enumerate() {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for &(j, w) in &filter_weights[i] {
            num += w * rho[j] * dc[j];
            den += w;
        }
        *dst = num / (rho[i].max(1e-9) * den.max(1e-30));
    }
}

/// Optimality Criteria (OC) update via bisection on volume constraint Lagrange multiplier.
fn optimality_criteria_update(
    rho: &[f64],
    rho_new: &mut [f64],
    dc_filtered: &[f64],
    elem_vols: &[f64],
    target_vol: f64,
) {
    let n_elems = rho.len();
    let move_lim = 0.2_f64;
    let eta = 0.5_f64;
    let mut l1 = 0.0_f64;
    let mut l2 = 1e12_f64;
    rho_new.copy_from_slice(rho);

    for _ in 0..80 {
        if l2 - l1 <= 1e-12 * (1.0 + l1 + l2) {
            break;
        }
        let lmid = 0.5 * (l1 + l2);
        let mut cur_vol = 0.0_f64;
        for ei in 0..n_elems {
            let b_e = (-dc_filtered[ei] / lmid.max(1e-30)).max(0.0);
            let cand = rho[ei] * b_e.powf(eta);
            let lo = (rho[ei] - move_lim).max(0.001);
            let hi = (rho[ei] + move_lim).min(1.0);
            let val = cand.clamp(lo, hi);
            rho_new[ei] = val;
            cur_vol += elem_vols[ei] * val;
        }
        if cur_vol > target_vol {
            l1 = lmid;
        } else {
            l2 = lmid;
        }
    }
}

/// Runs SIMP density-based compliance minimization subject to a volume fraction constraint,
/// mesh-independent sensitivity filtering, and Optimality Criteria updates.
#[allow(clippy::too_many_arguments)]
pub fn solve_simp_topology<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    cfg: &SimpConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<SimpResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    check_geometric_rigid_body_modes(mesh, bcs)?;
    let d_mat = material.elasticity_matrix()?;

    validate_simp_config(cfg)?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let n_elems = mesh.elements.len();
    let PrecomputedTetElements {
        kes: elem_kes,
        vols: elem_vols,
        centroids: elem_centroids,
    } = precompute_unit_tet_elements(mesh, &d_mat)?;
    let total_vol: f64 = elem_vols.iter().sum();
    if !total_vol.is_finite() || total_vol <= 0.0 {
        return Err(SimError::MeshQuality(
            "SIMP mesh has non-positive total volume".to_string(),
        ));
    }

    let f_global = assemble_structural_loads(mesh, loads, tractions)?;
    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_vals);

    // Precompute sensitivity filter neighbor lists H_ij = max(0, r_min - ||c_i - c_j||).
    let filter_weights = build_simp_filter_weights(&elem_centroids, cfg.filter_radius_mm);

    let rho_min = 1e-3_f64;
    let mut rho = vec![cfg.volume_fraction; n_elems];
    let mut rho_new = rho.clone();
    let mut scales = vec![0.0_f64; n_elems];
    let mut dc = vec![0.0_f64; n_elems];
    let mut dc_filtered = vec![0.0_f64; n_elems];
    let mut initial_compliance = 0.0_f64;
    let mut iterations = 0usize;
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];

    for iter in 0..cfg.max_iterations {
        for (dst, &r) in scales.iter_mut().zip(rho.iter()) {
            *dst = rho_min + (1.0 - rho_min) * r.powf(cfg.penalty);
        }
        let k_global =
            assemble_tet_stiffness_from_precomputed(&mesh.elements, &elem_kes, &scales, n_dof);
        let (full_u, _) = solve_partitioned_static::<R>(
            client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
        )?;

        let mut comp = 0.0_f64;
        for ei in 0..n_elems {
            let elem = &mesh.elements[ei];
            let edof = elem.len() * 3;
            gather_elem_u(elem, &full_u, &mut u_e[..edof]);
            let ce = quadratic_form_slice(&elem_kes[ei], &u_e[..edof], edof);
            comp += scales[ei] * ce;
            dc[ei] = -cfg.penalty * (1.0 - rho_min) * rho[ei].powf(cfg.penalty - 1.0) * ce;
        }

        if iter == 0 {
            initial_compliance = comp;
        }
        iterations = iter + 1;

        apply_sensitivity_filter(&mut dc_filtered, &filter_weights, &rho, &dc);

        let target_vol = cfg.volume_fraction * total_vol;
        optimality_criteria_update(&rho, &mut rho_new, &dc_filtered, &elem_vols, target_vol);

        let max_change = rho
            .iter()
            .zip(rho_new.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        std::mem::swap(&mut rho, &mut rho_new);
        if iter > 0 && max_change <= cfg.tol {
            break;
        }
    }

    // Re-evaluate final compliance at final updated densities so result matches densities.
    let final_scales: Vec<f64> = rho
        .iter()
        .map(|&r| rho_min + (1.0 - rho_min) * r.powf(cfg.penalty))
        .collect();
    let k_final =
        assemble_tet_stiffness_from_precomputed(&mesh.elements, &elem_kes, &final_scales, n_dof);
    let (u_final, _) = solve_partitioned_static::<R>(
        client, &k_final, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
    )?;
    let mut exact_final_comp = 0.0_f64;
    for ei in 0..n_elems {
        let elem = &mesh.elements[ei];
        let edof = elem.len() * 3;
        gather_elem_u(elem, &u_final, &mut u_e[..edof]);
        exact_final_comp +=
            final_scales[ei] * quadratic_form_slice(&elem_kes[ei], &u_e[..edof], edof);
    }
    let final_compliance = exact_final_comp;

    Ok(SimpResult {
        densities: rho,
        initial_compliance,
        final_compliance,
        iterations,
    })
}

struct PrecomputedTetElements {
    kes: Vec<Vec<f64>>,
    vols: Vec<f64>,
    centroids: Vec<[f64; 3]>,
}

fn precompute_unit_tet_elements(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
) -> Result<PrecomputedTetElements, SimError> {
    let mut kes = Vec::with_capacity(mesh.elements.len());
    let mut vols = Vec::with_capacity(mesh.elements.len());
    let mut centroids = Vec::with_capacity(mesh.elements.len());
    for elem in &mesh.elements {
        let (ke, vol, cent) = tet_element_stiffness(mesh, elem, d_mat)?;
        kes.push(ke);
        vols.push(vol);
        centroids.push(cent);
    }
    Ok(PrecomputedTetElements {
        kes,
        vols,
        centroids,
    })
}

fn assemble_tet_stiffness_from_precomputed(
    elements: &[Vec<usize>],
    kes: &[Vec<f64>],
    scales: &[f64],
    n_dof: usize,
) -> CsrMatrix {
    let mut builder = CsrBuilder::new(n_dof, n_dof);
    for (ei, elem) in elements.iter().enumerate() {
        scatter_element_matrix_csr(elem, &kes[ei], scales[ei], 3, &mut builder);
    }
    builder.build()
}

fn build_simp_filter_weights(elem_centroids: &[[f64; 3]], r_max: f64) -> Vec<Vec<(usize, f64)>> {
    let n_elems = elem_centroids.len();
    if r_max <= 0.0 {
        return (0..n_elems).map(|i| vec![(i, 1.0)]).collect();
    }
    let inv_r = r_max.recip();
    let grid_safe = n_elems > 128
        && inv_r.is_finite()
        && elem_centroids
            .iter()
            .all(|c| c.iter().all(|&x| (x * inv_r).abs() <= 1e9));
    if !grid_safe {
        return (0..n_elems)
            .map(|i| {
                let ci = elem_centroids[i];
                let mut nbrs = Vec::new();
                for (j, &cj) in elem_centroids.iter().enumerate() {
                    let w = r_max - norm3(sub3(ci, cj));
                    if w > 0.0 {
                        nbrs.push((j, w));
                    }
                }
                nbrs
            })
            .collect();
    }

    let cell_of = |c: [f64; 3]| -> [i64; 3] {
        [
            (c[0] * inv_r).floor() as i64,
            (c[1] * inv_r).floor() as i64,
            (c[2] * inv_r).floor() as i64,
        ]
    };
    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for (j, &cj) in elem_centroids.iter().enumerate() {
        grid.entry(cell_of(cj)).or_default().push(j);
    }

    (0..n_elems)
        .map(|i| {
            let ci = elem_centroids[i];
            let [gx, gy, gz] = cell_of(ci);
            let mut nbrs = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&[gx + dx, gy + dy, gz + dz]) {
                            for &j in bucket {
                                let w = r_max - norm3(sub3(ci, elem_centroids[j]));
                                if w > 0.0 {
                                    nbrs.push((j, w));
                                }
                            }
                        }
                    }
                }
            }
            nbrs.sort_unstable_by_key(|&(j, _)| j);
            nbrs
        })
        .collect()
}
