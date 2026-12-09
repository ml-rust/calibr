//! Multiphysics FEA extensions: augmented-Lagrangian multi-body contact with Coulomb friction,
//! two-step bolt preload with flange separation detection, 3D Euler-Bernoulli beam and
//! discrete Kirchhoff triangular (DKT) shell elements, and J2 von Mises elastoplasticity
//! with consistent radial return mapping.

use std::collections::BTreeSet;

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, CsrMatrix, SimError, check_finite_slice, check_float_dtype, cross3, dot3, norm3,
    scale3, solve_spd_csr_numr, sub3,
};
use crate::fea::{
    DirichletBc, IsotropicMaterial, NodalLoad, StaticFeaResult, SurfaceTraction, add_bt_d_b,
    assemble_structural_loads, assemble_tet_stiffness_slice_cancellable, b_matrix_at_grads,
    build_global_to_free_map, check_boundary_conditions, collect_dirichlet_maps,
    extract_displacements_mm, gather_elem_u, gather_tet10_coords, partition_structural_dofs,
    recover_tet_stresses_multimaterial, scatter_element_matrix_csr, solve_partitioned_static,
    strain_from_b, symmetrize_upper_to_lower, tet4_linear_grads, validate_and_build_d_mats,
    validate_mesh_for_fea, von_mises_stress,
};
use crate::mesher::{ElementOrder, TetMesh, tet_gauss4, tet10_eval_jacobian};

// ============================================================================
// 1. Multi-Body Contact & Coulomb Friction
// ============================================================================

/// Node-to-face contact pair specification between a slave node and a master triangle face.
///
/// The outward normal of `master_face` is defined by the right-hand rule on `[m0, m1, m2]`
/// (`(x1 - x0) x (x2 - x0)`) pointing from the master body toward the slave node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactPairSpec {
    /// Slave mesh node index.
    pub slave_node: usize,
    /// Master boundary triangle corner node indices `[m0, m1, m2]`.
    pub master_face: [usize; 3],
    /// Normal penalty stiffness `k_n` in `N/mm` (`> 0`).
    pub normal_stiffness_n_per_mm: f64,
    /// Coulomb friction coefficient `mu >= 0` (`0.0` for frictionless contact).
    pub friction_coeff: f64,
    /// Tributary contact area associated with `slave_node` in `mm^2` (`> 0`) for pressure output.
    pub contact_area_mm2: f64,
}

/// Active-set status of a contact pair at convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactStatus {
    /// Positive gap (`g_n >= 0`) with zero normal traction.
    Separated,
    /// Closed contact with tangential traction strictly inside the Coulomb cone.
    Stick,
    /// Closed contact sliding on the Coulomb friction cone (`||f_t|| = mu * f_n`).
    Slip,
}

/// Per-pair contact solution quantities at convergence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactPairResult {
    /// Compressive normal contact force `f_n >= 0` in Newtons.
    pub normal_force_n: f64,
    /// Compressive normal contact pressure `p_n = f_n / A >= 0` in MPa.
    pub contact_pressure_mpa: f64,
    /// Tangential friction force magnitude `||f_t|| >= 0` in Newtons.
    pub tangential_force_n: f64,
    /// Final normal gap `g_n` in millimeters (`< 0` denotes residual interpenetration).
    pub final_gap_mm: f64,
    /// Tangential slip magnitude in millimeters.
    pub slip_mm: f64,
    /// Final contact state (`Separated`, `Stick`, or `Slip`).
    pub status: ContactStatus,
}

/// Configuration for the augmented-Lagrangian / active-set contact solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactSolverConfig {
    /// Maximum outer augmented-Lagrangian / active-set iterations (`>= 1`).
    pub max_iterations: usize,
    /// Maximum allowable residual normal interpenetration in millimeters (`> 0`).
    pub gap_tol_mm: f64,
    /// Relative force update convergence tolerance (`> 0`).
    pub force_tol: f64,
}

impl Default for ContactSolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 40,
            gap_tol_mm: 1e-6,
            force_tol: 1e-6,
        }
    }
}

/// Result of a static multi-body contact FEA solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactStaticResult {
    /// Full structural displacement and stress fields.
    pub static_result: StaticFeaResult,
    /// Per-pair contact forces, pressures, gaps, slips, and stick/slip status.
    pub pair_results: Vec<ContactPairResult>,
    /// Number of outer augmented-Lagrangian iterations executed.
    pub iterations: usize,
    /// Whether active-set and gap tolerances converged within `max_iterations`.
    pub converged: bool,
}

struct PreparedContactPair {
    slave_node: usize,
    master_face: [usize; 3],
    weights: [f64; 3],
    normal: [f64; 3],
    tangent1: [f64; 3],
    tangent2: [f64; 3],
    initial_gap_mm: f64,
    k_n: f64,
    k_t: f64,
    mu: f64,
    area_mm2: f64,
}

fn orthonormal_tangents(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1_raw = cross3(n, ref_v);
    let t1 = scale3(t1_raw, norm3(t1_raw).recip());
    let t2 = cross3(n, t1);
    (t1, t2)
}

fn project_point_barycentric(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 1e-24 {
        return [1.0 / 3.0; 3];
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let uc = u.clamp(0.0, 1.0);
    let vc = v.clamp(0.0, 1.0);
    let wc = w.clamp(0.0, 1.0);
    let sum = uc + vc + wc;
    if sum <= 1e-24 {
        [1.0 / 3.0; 3]
    } else {
        [uc / sum, vc / sum, wc / sum]
    }
}

fn prepare_contact_pairs(
    mesh: &TetMesh,
    pairs: &[ContactPairSpec],
) -> Result<Vec<PreparedContactPair>, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut prepared = Vec::with_capacity(pairs.len());
    for (idx, p) in pairs.iter().enumerate() {
        if p.slave_node >= n_nodes {
            return Err(SimError::InvalidParameter(format!(
                "contact pair {idx} slave_node {} >= num_nodes ({n_nodes})",
                p.slave_node
            )));
        }
        for &m in &p.master_face {
            if m >= n_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "contact pair {idx} master_face node {m} >= num_nodes ({n_nodes})"
                )));
            }
            if m == p.slave_node {
                return Err(SimError::InvalidParameter(format!(
                    "contact pair {idx} slave_node {m} also appears in master_face"
                )));
            }
        }
        if !p.normal_stiffness_n_per_mm.is_finite() || p.normal_stiffness_n_per_mm <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "contact pair {idx} normal_stiffness_n_per_mm must be finite and > 0, got {}",
                p.normal_stiffness_n_per_mm
            )));
        }
        if !p.friction_coeff.is_finite() || p.friction_coeff < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "contact pair {idx} friction_coeff must be finite and >= 0, got {}",
                p.friction_coeff
            )));
        }
        if !p.contact_area_mm2.is_finite() || p.contact_area_mm2 <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "contact pair {idx} contact_area_mm2 must be finite and > 0, got {}",
                p.contact_area_mm2
            )));
        }

        let xs = mesh.nodes[p.slave_node];
        let x0 = mesh.nodes[p.master_face[0]];
        let x1 = mesh.nodes[p.master_face[1]];
        let x2 = mesh.nodes[p.master_face[2]];
        let raw_n = cross3(sub3(x1, x0), sub3(x2, x0));
        let n_len = norm3(raw_n);
        if !n_len.is_finite() || n_len <= 1e-18 {
            return Err(SimError::InvalidParameter(format!(
                "contact pair {idx} has degenerate master_face triangle"
            )));
        }
        let normal = scale3(raw_n, n_len.recip());
        let weights = project_point_barycentric(xs, x0, x1, x2);
        let x_proj = [
            weights[0] * x0[0] + weights[1] * x1[0] + weights[2] * x2[0],
            weights[0] * x0[1] + weights[1] * x1[1] + weights[2] * x2[1],
            weights[0] * x0[2] + weights[1] * x1[2] + weights[2] * x2[2],
        ];
        let initial_gap_mm = dot3(sub3(xs, x_proj), normal);
        let (tangent1, tangent2) = orthonormal_tangents(normal);
        prepared.push(PreparedContactPair {
            slave_node: p.slave_node,
            master_face: p.master_face,
            weights,
            normal,
            tangent1,
            tangent2,
            initial_gap_mm,
            k_n: p.normal_stiffness_n_per_mm,
            k_t: 0.5 * p.normal_stiffness_n_per_mm,
            mu: p.friction_coeff,
            area_mm2: p.contact_area_mm2,
        });
    }
    Ok(prepared)
}

fn contact_pair_dof_coeffs(pair: &PreparedContactPair, dir: [f64; 3]) -> [(usize, f64); 12] {
    let mut out = [(0usize, 0.0_f64); 12];
    for d in 0..3 {
        out[d] = (3 * pair.slave_node + d, dir[d]);
    }
    for m in 0..3 {
        let w = -pair.weights[m];
        for d in 0..3 {
            out[3 + 3 * m + d] = (3 * pair.master_face[m] + d, w * dir[d]);
        }
    }
    out
}

fn add_rank1_to_builder(builder: &mut CsrBuilder, coeffs: &[(usize, f64)], scale: f64) {
    if scale == 0.0 {
        return;
    }
    for &(r, cr) in coeffs {
        if cr == 0.0 {
            continue;
        }
        let sr = scale * cr;
        for &(c, cc) in coeffs {
            if cc != 0.0 {
                builder.add(r, c, sr * cc);
            }
        }
    }
}

fn csr_to_builder(csr: &CsrMatrix) -> CsrBuilder {
    let mut builder = CsrBuilder::new(csr.n_rows, csr.n_cols);
    for r in 0..csr.n_rows {
        let start = csr.row_ptr[r];
        let end = csr.row_ptr[r + 1];
        for idx in start..end {
            builder.add(r, csr.col_idx[idx], csr.values[idx]);
        }
    }
    builder
}

fn contact_relative_disp(pair: &PreparedContactPair, full_u: &[f64]) -> [f64; 3] {
    let us = [
        full_u[3 * pair.slave_node],
        full_u[3 * pair.slave_node + 1],
        full_u[3 * pair.slave_node + 2],
    ];
    let mut um = [0.0_f64; 3];
    for m in 0..3 {
        let w = pair.weights[m];
        let base = 3 * pair.master_face[m];
        um[0] += w * full_u[base];
        um[1] += w * full_u[base + 1];
        um[2] += w * full_u[base + 2];
    }
    sub3(us, um)
}

fn add_active_normal_terms(
    pair: &PreparedContactPair,
    lambda_n_i: f64,
    k_builder: &mut CsrBuilder,
    f_eff: &mut [f64],
) {
    let c_n = contact_pair_dof_coeffs(pair, pair.normal);
    add_rank1_to_builder(k_builder, &c_n, pair.k_n);
    let rhs_n = lambda_n_i - pair.k_n * pair.initial_gap_mm;
    for &(dof, coeff) in &c_n {
        f_eff[dof] += coeff * rhs_n;
    }
}

fn build_contact_pair_results(
    prepared: &[PreparedContactPair],
    full_u: &[f64],
    lambda_n: &[f64],
    lambda_t: Option<&[[f64; 2]]>,
    status: &[ContactStatus],
) -> Vec<ContactPairResult> {
    let mut pair_results = Vec::with_capacity(prepared.len());
    for (i, pair) in prepared.iter().enumerate() {
        let u_rel = contact_relative_disp(pair, full_u);
        let final_gap_mm = pair.initial_gap_mm + dot3(u_rel, pair.normal);
        let u_t1 = dot3(u_rel, pair.tangent1);
        let u_t2 = dot3(u_rel, pair.tangent2);
        let slip_mm = (u_t1 * u_t1 + u_t2 * u_t2).sqrt();
        let normal_force_n = lambda_n[i];
        let tangential_force_n =
            lambda_t.map_or(0.0, |lt| (lt[i][0] * lt[i][0] + lt[i][1] * lt[i][1]).sqrt());
        pair_results.push(ContactPairResult {
            normal_force_n,
            contact_pressure_mpa: normal_force_n / pair.area_mm2,
            tangential_force_n,
            final_gap_mm,
            slip_mm,
            status: status[i],
        });
    }
    pair_results
}

/// Solves a static multi-body contact problem with Coulomb friction using an
/// augmented-Lagrangian active-set iteration on top of `numr`.
#[allow(clippy::too_many_arguments)]
pub fn solve_contact_static<R>(
    client: &R::Client,
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    contact_pairs: &[ContactPairSpec],
    config: &ContactSolverConfig,
    dtype: DType,
) -> Result<ContactStaticResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_contact_static_inner::<R>(
        client,
        mesh,
        std::slice::from_ref(material),
        None,
        bcs,
        loads,
        tractions,
        contact_pairs,
        config,
        dtype,
    )
}

/// Solves a static multi-body contact problem with Coulomb friction across multiple isotropic
/// materials assigned per tetrahedral element.
#[allow(clippy::too_many_arguments)]
pub fn solve_contact_static_multimaterial<R>(
    client: &R::Client,
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    contact_pairs: &[ContactPairSpec],
    config: &ContactSolverConfig,
    dtype: DType,
) -> Result<ContactStaticResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_contact_static_inner::<R>(
        client,
        mesh,
        materials,
        Some(element_material_ids),
        bcs,
        loads,
        tractions,
        contact_pairs,
        config,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_contact_static_inner<R>(
    client: &R::Client,
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: Option<&[usize]>,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    contact_pairs: &[ContactPairSpec],
    config: &ContactSolverConfig,
    dtype: DType,
) -> Result<ContactStaticResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    let d_mats = validate_and_build_d_mats(mesh, materials, element_material_ids)?;
    check_boundary_conditions(mesh.nodes.len(), bcs)?;
    if config.max_iterations == 0
        || !config.gap_tol_mm.is_finite()
        || config.gap_tol_mm <= 0.0
        || !config.force_tol.is_finite()
        || config.force_tol <= 0.0
    {
        return Err(SimError::InvalidParameter(
            "ContactSolverConfig requires max_iterations >= 1 and finite positive tolerances"
                .to_string(),
        ));
    }

    let prepared = prepare_contact_pairs(mesh, contact_pairs)?;
    let k_base =
        assemble_tet_stiffness_slice_cancellable(mesh, &d_mats, element_material_ids, None, None)?;
    let f_base = assemble_structural_loads(mesh, loads, tractions)?;
    let (fixed_mask, prescribed) = collect_dirichlet_maps(mesh.nodes.len(), bcs)?;
    let (free, cons, u_c) = partition_structural_dofs(&fixed_mask, &prescribed);
    let n_dof = mesh.nodes.len() * 3;

    let n_pairs = prepared.len();
    let mut lambda_n = vec![0.0_f64; n_pairs];
    let mut lambda_t = vec![[0.0_f64; 2]; n_pairs];
    let mut status: Vec<ContactStatus> = prepared
        .iter()
        .map(|p| {
            if p.initial_gap_mm <= 1e-6 {
                ContactStatus::Stick
            } else {
                ContactStatus::Separated
            }
        })
        .collect();

    let mut full_u = Vec::new();
    let mut f_eff = vec![0.0_f64; n_dof];
    let mut eq_res = 0.0_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        let mut k_builder = csr_to_builder(&k_base);
        f_eff.copy_from_slice(&f_base);

        for (i, pair) in prepared.iter().enumerate() {
            if status[i] == ContactStatus::Separated {
                continue;
            }
            add_active_normal_terms(pair, lambda_n[i], &mut k_builder, &mut f_eff);

            if pair.mu > 0.0 {
                let c_t1 = contact_pair_dof_coeffs(pair, pair.tangent1);
                let c_t2 = contact_pair_dof_coeffs(pair, pair.tangent2);
                if status[i] == ContactStatus::Stick {
                    add_rank1_to_builder(&mut k_builder, &c_t1, pair.k_t);
                    add_rank1_to_builder(&mut k_builder, &c_t2, pair.k_t);
                }
                for &(dof, coeff) in &c_t1 {
                    f_eff[dof] -= coeff * lambda_t[i][0];
                }
                for &(dof, coeff) in &c_t2 {
                    f_eff[dof] -= coeff * lambda_t[i][1];
                }
            }
        }

        let k_iter = k_builder.build();
        let (u_iter, res_iter) = solve_partitioned_static::<R>(
            client, &k_iter, &f_eff, &free, &cons, &u_c, n_dof, dtype,
        )?;
        check_finite_slice(&u_iter, "contact displacement vector")?;
        full_u = u_iter;
        eq_res = res_iter;

        let mut active_changed = false;
        let mut max_penetration = 0.0_f64;
        let mut max_force_delta = 0.0_f64;
        let mut max_force_scale = 1.0_f64;

        for (i, pair) in prepared.iter().enumerate() {
            let u_rel = contact_relative_disp(pair, &full_u);
            let g_n = pair.initial_gap_mm + dot3(u_rel, pair.normal);
            let f_n_trial = lambda_n[i] - pair.k_n * g_n;

            if f_n_trial > 0.0 {
                let prev_n = lambda_n[i];
                lambda_n[i] = f_n_trial;
                max_force_delta = max_force_delta.max((f_n_trial - prev_n).abs());
                max_force_scale = max_force_scale.max(f_n_trial.abs());
                if g_n < 0.0 {
                    max_penetration = max_penetration.max(-g_n);
                }

                let next_status = if pair.mu > 0.0 {
                    let u_t1 = dot3(u_rel, pair.tangent1);
                    let u_t2 = dot3(u_rel, pair.tangent2);
                    let ft_trial = [
                        lambda_t[i][0] + pair.k_t * u_t1,
                        lambda_t[i][1] + pair.k_t * u_t2,
                    ];
                    let ft_norm = (ft_trial[0] * ft_trial[0] + ft_trial[1] * ft_trial[1]).sqrt();
                    let limit = pair.mu * lambda_n[i];
                    let (next_lt, next_st) = if ft_norm <= limit + 1e-12 {
                        (ft_trial, ContactStatus::Stick)
                    } else {
                        let scale = limit / ft_norm;
                        (
                            [ft_trial[0] * scale, ft_trial[1] * scale],
                            ContactStatus::Slip,
                        )
                    };
                    let df = ((next_lt[0] - lambda_t[i][0]).powi(2)
                        + (next_lt[1] - lambda_t[i][1]).powi(2))
                    .sqrt();
                    max_force_delta = max_force_delta.max(df);
                    lambda_t[i] = next_lt;
                    next_st
                } else {
                    lambda_t[i] = [0.0, 0.0];
                    ContactStatus::Stick
                };
                if next_status != status[i] {
                    active_changed = true;
                    status[i] = next_status;
                }
            } else {
                if status[i] != ContactStatus::Separated {
                    active_changed = true;
                    status[i] = ContactStatus::Separated;
                }
                max_force_delta = max_force_delta.max(lambda_n[i].abs());
                lambda_n[i] = 0.0;
                lambda_t[i] = [0.0, 0.0];
            }
        }

        if !active_changed
            && max_penetration <= config.gap_tol_mm
            && max_force_delta <= config.force_tol * max_force_scale
        {
            converged = true;
            break;
        }
    }

    let static_result =
        build_static_result_from_u(mesh, &d_mats, element_material_ids, &full_u, eq_res)?;
    let pair_results =
        build_contact_pair_results(&prepared, &full_u, &lambda_n, Some(&lambda_t), &status);

    Ok(ContactStaticResult {
        static_result,
        pair_results,
        iterations,
        converged,
    })
}

// ============================================================================
// 2. Bolt Preload (Two-Step Pretension & Flange Separation)
// ============================================================================

/// Pretension bolt specification across a split shank cross-section.
///
/// Each pair `(upper_node, lower_node)` links coincident nodes on the `+axis` and `-axis` sides
/// of the bolt pretension cut. Step 1 applies equal and opposite axial pretension forces totaling
/// `pretension_force_n` to pull the two shank halves together; Step 2 locks the resulting axial
/// pretension closure while applying external service loads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoltPreloadSpec {
    /// Target axial bolt pretension force `F_p` in Newtons (`> 0`).
    pub pretension_force_n: f64,
    /// Unit (or non-zero) bolt axis pointing from the lower half toward the upper half.
    pub bolt_axis: [f64; 3],
    /// Coincident split-section node pairs `(upper_node, lower_node)` across the pretension cut.
    pub split_node_pairs: Vec<(usize, usize)>,
    /// Kinematic locking penalty stiffness in `N/mm` (`> 0`) for transverse tie and Step 2 axial lock.
    pub lock_stiffness_n_per_mm: f64,
}

/// Output of a two-step bolt preload and external service-load FEA solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoltPreloadResult {
    /// Step 1 result after axial bolt pretension with zero external service load.
    pub preload_step: StaticFeaResult,
    /// Step 2 result with pretension closure locked under external service loads.
    pub service_step: StaticFeaResult,
    /// Mean axial pretension closure `delta_p` in millimeters per bolt from Step 1.
    pub bolt_pretension_closure_mm: Vec<f64>,
    /// Final axial bolt tension force in Newtons per bolt after Step 2.
    pub bolt_final_axial_force_n: Vec<f64>,
    /// Total residual flange clamping force in Newtons across all flange contact pairs.
    pub flange_clamping_force_n: f64,
    /// True when flange contact pairs have fully separated (`flange_clamping_force_n <= 0`).
    pub flange_separated: bool,
    /// Per-pair flange contact state after Step 2.
    pub contact_results: Vec<ContactPairResult>,
}

type BoltFrame = ([f64; 3], [f64; 3], [f64; 3]);

fn validate_and_normalize_bolts(
    num_nodes: usize,
    bolts: &[BoltPreloadSpec],
) -> Result<Vec<BoltFrame>, SimError> {
    if bolts.is_empty() {
        return Err(SimError::InvalidParameter(
            "solve_bolt_preload_static requires at least one BoltPreloadSpec".to_string(),
        ));
    }
    let mut frames = Vec::with_capacity(bolts.len());
    for (bi, bolt) in bolts.iter().enumerate() {
        if !bolt.pretension_force_n.is_finite() || bolt.pretension_force_n <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "bolt {bi} pretension_force_n must be finite and > 0, got {}",
                bolt.pretension_force_n
            )));
        }
        if !bolt.lock_stiffness_n_per_mm.is_finite() || bolt.lock_stiffness_n_per_mm <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "bolt {bi} lock_stiffness_n_per_mm must be finite and > 0, got {}",
                bolt.lock_stiffness_n_per_mm
            )));
        }
        if bolt.split_node_pairs.is_empty() {
            return Err(SimError::InvalidParameter(format!(
                "bolt {bi} split_node_pairs must be non-empty"
            )));
        }
        for &(up, lo) in &bolt.split_node_pairs {
            if up >= num_nodes || lo >= num_nodes || up == lo {
                return Err(SimError::InvalidParameter(format!(
                    "bolt {bi} invalid split pair ({up}, {lo}) for {num_nodes} nodes"
                )));
            }
        }
        let ax_len = norm3(bolt.bolt_axis);
        if !ax_len.is_finite() || ax_len <= 1e-18 {
            return Err(SimError::InvalidParameter(format!(
                "bolt {bi} bolt_axis must be non-zero"
            )));
        }
        let axis = scale3(bolt.bolt_axis, ax_len.recip());
        let (t1, t2) = orthonormal_tangents(axis);
        frames.push((axis, t1, t2));
    }
    Ok(frames)
}

fn pair_diff_coeffs(up: usize, lo: usize, dir: [f64; 3]) -> [(usize, f64); 6] {
    [
        (3 * up, dir[0]),
        (3 * up + 1, dir[1]),
        (3 * up + 2, dir[2]),
        (3 * lo, -dir[0]),
        (3 * lo + 1, -dir[1]),
        (3 * lo + 2, -dir[2]),
    ]
}

fn build_static_result_from_u(
    mesh: &TetMesh,
    d_mats: &[[[f64; 6]; 6]],
    element_material_ids: Option<&[usize]>,
    full_u: &[f64],
    eq_res: f64,
) -> Result<StaticFeaResult, SimError> {
    let (element_von_mises_mpa, nodal_stress_mpa) =
        recover_tet_stresses_multimaterial(mesh, d_mats, element_material_ids, full_u)?;
    let (displacements_mm, max_displacement_mm) =
        extract_displacements_mm(full_u, mesh.nodes.len());
    let max_von_mises_mpa = element_von_mises_mpa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    Ok(StaticFeaResult {
        displacements_mm,
        element_von_mises_mpa,
        nodal_stress_mpa,
        max_displacement_mm,
        max_von_mises_mpa,
        equilibrium_residual: eq_res,
        reaction_forces_n: vec![[0.0; 3]; mesh.nodes.len()],
        total_reaction_n: [0.0; 3],
        total_applied_load_n: [0.0; 3],
        reaction_balance_residual_n: 0.0,
    })
}

/// Solves a two-step bolted-joint FEA problem: Step 1 applies axial bolt pretension across
/// split-section node pairs, and Step 2 locks pretension closure under external service loads
/// and optional flange contact pairs.
#[allow(clippy::too_many_arguments)]
pub fn solve_bolt_preload_static<R>(
    client: &R::Client,
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    bolts: &[BoltPreloadSpec],
    service_loads: &[NodalLoad],
    service_tractions: &[SurfaceTraction],
    flange_contact_pairs: &[ContactPairSpec],
    contact_config: &ContactSolverConfig,
    dtype: DType,
) -> Result<BoltPreloadResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_bolt_preload_static_inner::<R>(
        client,
        mesh,
        std::slice::from_ref(material),
        None,
        bcs,
        bolts,
        service_loads,
        service_tractions,
        flange_contact_pairs,
        contact_config,
        dtype,
    )
}

/// Solves a two-step bolted-joint FEA problem across multiple isotropic materials assigned per
/// tetrahedral element.
#[allow(clippy::too_many_arguments)]
pub fn solve_bolt_preload_static_multimaterial<R>(
    client: &R::Client,
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    bcs: &[DirichletBc],
    bolts: &[BoltPreloadSpec],
    service_loads: &[NodalLoad],
    service_tractions: &[SurfaceTraction],
    flange_contact_pairs: &[ContactPairSpec],
    contact_config: &ContactSolverConfig,
    dtype: DType,
) -> Result<BoltPreloadResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_bolt_preload_static_inner::<R>(
        client,
        mesh,
        materials,
        Some(element_material_ids),
        bcs,
        bolts,
        service_loads,
        service_tractions,
        flange_contact_pairs,
        contact_config,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_bolt_preload_static_inner<R>(
    client: &R::Client,
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: Option<&[usize]>,
    bcs: &[DirichletBc],
    bolts: &[BoltPreloadSpec],
    service_loads: &[NodalLoad],
    service_tractions: &[SurfaceTraction],
    flange_contact_pairs: &[ContactPairSpec],
    contact_config: &ContactSolverConfig,
    dtype: DType,
) -> Result<BoltPreloadResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    let d_mats = validate_and_build_d_mats(mesh, materials, element_material_ids)?;
    check_boundary_conditions(mesh.nodes.len(), bcs)?;
    let frames = validate_and_normalize_bolts(mesh.nodes.len(), bolts)?;
    let prepared_contact = prepare_contact_pairs(mesh, flange_contact_pairs)?;

    let k_base =
        assemble_tet_stiffness_slice_cancellable(mesh, &d_mats, element_material_ids, None, None)?;
    let (fixed_mask, prescribed) = collect_dirichlet_maps(mesh.nodes.len(), bcs)?;
    let (free, cons, u_c) = partition_structural_dofs(&fixed_mask, &prescribed);
    let n_dof = mesh.nodes.len() * 3;

    // Step 1: Apply axial pretension forces across split section + uniform pretension-plane
    // coupling + transverse tie + flange contact.
    let mut f_step1 = vec![0.0_f64; n_dof];
    let mut k_step1_base = csr_to_builder(&k_base);
    for (bolt, &(axis, t1, t2)) in bolts.iter().zip(frames.iter()) {
        let f_per_pair = bolt.pretension_force_n / (bolt.split_node_pairs.len() as f64);
        let (up0, lo0) = bolt.split_node_pairs[0];
        let c_ax0 = pair_diff_coeffs(up0, lo0, axis);
        for (pair_idx, &(up, lo)) in bolt.split_node_pairs.iter().enumerate() {
            for d in 0..3 {
                f_step1[3 * up + d] -= f_per_pair * axis[d];
                f_step1[3 * lo + d] += f_per_pair * axis[d];
            }
            let c_t1 = pair_diff_coeffs(up, lo, t1);
            let c_t2 = pair_diff_coeffs(up, lo, t2);
            add_rank1_to_builder(&mut k_step1_base, &c_t1, bolt.lock_stiffness_n_per_mm);
            add_rank1_to_builder(&mut k_step1_base, &c_t2, bolt.lock_stiffness_n_per_mm);
            if pair_idx > 0 {
                // Enforce planar pretension section: (u_up - u_lo).axis = (u_up0 - u_lo0).axis.
                let c_ax = pair_diff_coeffs(up, lo, axis);
                let mut diff_plane = [(0usize, 0.0_f64); 12];
                for k in 0..6 {
                    diff_plane[k] = c_ax[k];
                    diff_plane[6 + k] = (c_ax0[k].0, -c_ax0[k].1);
                }
                add_rank1_to_builder(&mut k_step1_base, &diff_plane, bolt.lock_stiffness_n_per_mm);
            }
        }
    }
    let k_step1_csr = k_step1_base.build();

    let (u_step1, res_step1, _) = solve_with_contact_loop::<R>(
        client,
        &k_step1_csr,
        &f_step1,
        &free,
        &cons,
        &u_c,
        n_dof,
        &prepared_contact,
        contact_config,
        dtype,
    )?;
    let preload_step =
        build_static_result_from_u(mesh, &d_mats, element_material_ids, &u_step1, res_step1)?;

    // Measure pretension closure per pair from Step 1: delta_p = (u_lo - u_up) . axis.
    let mut bolt_pair_closures: Vec<Vec<f64>> = Vec::with_capacity(bolts.len());
    let mut bolt_pretension_closure_mm = Vec::with_capacity(bolts.len());
    for (bolt, &(axis, _, _)) in bolts.iter().zip(frames.iter()) {
        let mut closures = Vec::with_capacity(bolt.split_node_pairs.len());
        let mut sum = 0.0_f64;
        for &(up, lo) in &bolt.split_node_pairs {
            let u_up = [u_step1[3 * up], u_step1[3 * up + 1], u_step1[3 * up + 2]];
            let u_lo = [u_step1[3 * lo], u_step1[3 * lo + 1], u_step1[3 * lo + 2]];
            let delta_p = dot3(sub3(u_lo, u_up), axis);
            closures.push(delta_p);
            sum += delta_p;
        }
        bolt_pretension_closure_mm.push(sum / (bolt.split_node_pairs.len() as f64));
        bolt_pair_closures.push(closures);
    }

    // Step 2: Lock pretension closure (u_up - u_lo) . axis = -delta_p + apply service loads.
    let mut f_step2 = assemble_structural_loads(mesh, service_loads, service_tractions)?;
    let mut k_step2_base = csr_to_builder(&k_base);
    for ((bolt, &(axis, t1, t2)), closures) in bolts
        .iter()
        .zip(frames.iter())
        .zip(bolt_pair_closures.iter())
    {
        let f_per_pair = bolt.pretension_force_n / (bolt.split_node_pairs.len() as f64);
        for (&(up, lo), &delta_p) in bolt.split_node_pairs.iter().zip(closures.iter()) {
            let c_ax = pair_diff_coeffs(up, lo, axis);
            let c_t1 = pair_diff_coeffs(up, lo, t1);
            let c_t2 = pair_diff_coeffs(up, lo, t2);
            // Augmented penalty lock around the Step 1 pretension force and closure:
            // F_bolt_pair = f_per_pair + k_lock * ((u_up - u_lo).axis + delta_p)
            // Virtual work adds k_lock * c_ax c_ax^T to K and -(f_per_pair + k_lock * delta_p) * c_ax to RHS.
            add_rank1_to_builder(&mut k_step2_base, &c_ax, bolt.lock_stiffness_n_per_mm);
            add_rank1_to_builder(&mut k_step2_base, &c_t1, bolt.lock_stiffness_n_per_mm);
            add_rank1_to_builder(&mut k_step2_base, &c_t2, bolt.lock_stiffness_n_per_mm);
            let rhs_scale = -(f_per_pair + bolt.lock_stiffness_n_per_mm * delta_p);
            for &(dof, coeff) in &c_ax {
                f_step2[dof] += coeff * rhs_scale;
            }
        }
    }
    let k_step2_csr = k_step2_base.build();

    let (u_step2, res_step2, contact_results) = solve_with_contact_loop::<R>(
        client,
        &k_step2_csr,
        &f_step2,
        &free,
        &cons,
        &u_c,
        n_dof,
        &prepared_contact,
        contact_config,
        dtype,
    )?;
    let service_step =
        build_static_result_from_u(mesh, &d_mats, element_material_ids, &u_step2, res_step2)?;

    let mut bolt_final_axial_force_n = Vec::with_capacity(bolts.len());
    for ((bolt, &(axis, _, _)), closures) in bolts
        .iter()
        .zip(frames.iter())
        .zip(bolt_pair_closures.iter())
    {
        let f_per_pair = bolt.pretension_force_n / (bolt.split_node_pairs.len() as f64);
        let mut total_force = 0.0_f64;
        for (&(up, lo), &delta_p) in bolt.split_node_pairs.iter().zip(closures.iter()) {
            let u_up = [u_step2[3 * up], u_step2[3 * up + 1], u_step2[3 * up + 2]];
            let u_lo = [u_step2[3 * lo], u_step2[3 * lo + 1], u_step2[3 * lo + 2]];
            let rel_ax = dot3(sub3(u_up, u_lo), axis);
            total_force += f_per_pair + bolt.lock_stiffness_n_per_mm * (rel_ax + delta_p);
        }
        bolt_final_axial_force_n.push(total_force);
    }

    let flange_clamping_force_n: f64 = contact_results.iter().map(|c| c.normal_force_n).sum();
    let flange_separated = !contact_results.is_empty()
        && contact_results
            .iter()
            .all(|c| c.status == ContactStatus::Separated);

    Ok(BoltPreloadResult {
        preload_step,
        service_step,
        bolt_pretension_closure_mm,
        bolt_final_axial_force_n,
        flange_clamping_force_n,
        flange_separated,
        contact_results,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_with_contact_loop<R>(
    client: &R::Client,
    k_base: &CsrMatrix,
    f_base: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    prepared: &[PreparedContactPair],
    config: &ContactSolverConfig,
    dtype: DType,
) -> Result<(Vec<f64>, f64, Vec<ContactPairResult>), SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    if prepared.is_empty() {
        let (u, res) =
            solve_partitioned_static::<R>(client, k_base, f_base, free, cons, u_c, n_dof, dtype)?;
        return Ok((u, res, Vec::new()));
    }

    let n_pairs = prepared.len();
    let mut lambda_n = vec![0.0_f64; n_pairs];
    let mut status: Vec<ContactStatus> = prepared
        .iter()
        .map(|p| {
            if p.initial_gap_mm <= 1e-6 {
                ContactStatus::Stick
            } else {
                ContactStatus::Separated
            }
        })
        .collect();

    let mut full_u = vec![0.0_f64; n_dof];
    let mut f_eff = vec![0.0_f64; n_dof];
    let mut eq_res = 0.0_f64;

    for _ in 0..config.max_iterations {
        let mut k_builder = csr_to_builder(k_base);
        f_eff.copy_from_slice(f_base);
        for (i, pair) in prepared.iter().enumerate() {
            if status[i] == ContactStatus::Separated {
                continue;
            }
            add_active_normal_terms(pair, lambda_n[i], &mut k_builder, &mut f_eff);
        }
        let k_iter = k_builder.build();
        let (u_iter, res_iter) =
            solve_partitioned_static::<R>(client, &k_iter, &f_eff, free, cons, u_c, n_dof, dtype)?;
        full_u = u_iter;
        eq_res = res_iter;

        let mut changed = false;
        let mut max_pen = 0.0_f64;
        let mut max_df = 0.0_f64;
        let mut max_f = 1.0_f64;
        for (i, pair) in prepared.iter().enumerate() {
            let u_rel = contact_relative_disp(pair, &full_u);
            let g_n = pair.initial_gap_mm + dot3(u_rel, pair.normal);
            let f_trial = lambda_n[i] - pair.k_n * g_n;
            if f_trial > 0.0 {
                max_df = max_df.max((f_trial - lambda_n[i]).abs());
                max_f = max_f.max(f_trial.abs());
                lambda_n[i] = f_trial;
                if g_n < 0.0 {
                    max_pen = max_pen.max(-g_n);
                }
                if status[i] == ContactStatus::Separated {
                    status[i] = ContactStatus::Stick;
                    changed = true;
                }
            } else {
                max_df = max_df.max(lambda_n[i].abs());
                lambda_n[i] = 0.0;
                if status[i] != ContactStatus::Separated {
                    status[i] = ContactStatus::Separated;
                    changed = true;
                }
            }
        }
        if !changed && max_pen <= config.gap_tol_mm && max_df <= config.force_tol * max_f {
            break;
        }
    }

    let pair_results = build_contact_pair_results(prepared, &full_u, &lambda_n, None, &status);
    Ok((full_u, eq_res, pair_results))
}

// ============================================================================
// 3. 3D Euler-Bernoulli Beam & DKT Triangular Shell Elements
// ============================================================================

/// 12-DOF 3D Euler-Bernoulli frame/beam element with axial, torsional, and 2-axis bending stiffness.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Beam3dElement {
    /// End node indices `[n0, n1]`.
    pub nodes: [usize; 2],
    /// Young's modulus `E` in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Shear modulus `G` in MPa (`> 0`).
    pub shear_modulus_mpa: f64,
    /// Cross-sectional area `A` in `mm^2` (`> 0`).
    pub area_mm2: f64,
    /// Second moment of area `I_y` about local `y` axis in `mm^4` (`> 0`).
    pub iy_mm4: f64,
    /// Second moment of area `I_z` about local `z` axis in `mm^4` (`> 0`).
    pub iz_mm4: f64,
    /// Torsional constant `J` in `mm^4` (`> 0`).
    pub j_mm4: f64,
    /// Reference up vector used to orient local `z` (and `y = z x x`) orthogonal to beam axis.
    pub ref_up: [f64; 3],
}

/// 18-DOF flat triangular shell element combining Constant Strain Triangle (CST) membrane
/// and Discrete Kirchhoff Triangle (DKT) plate bending with drilling stabilization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShellTri3Element {
    /// Corner node indices `[n0, n1, n2]` ordered counterclockwise around the positive shell normal.
    pub nodes: [usize; 3],
    /// Shell wall thickness `t` in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Young's modulus `E` in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio `nu` in `(-1, 0.5)`.
    pub poisson_ratio: f64,
}

/// Uniform normal pressure load applied to a [`ShellTri3Element`] in MPa (`N/mm^2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShellPressureLoad {
    /// Target shell element index in the `shells` slice.
    pub shell_index: usize,
    /// Normal pressure in MPa acting along the shell element's positive normal.
    pub pressure_mpa: f64,
}

/// 6-DOF essential displacement/rotation boundary condition (`[ux, uy, uz, rx, ry, rz]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirichletBc6 {
    /// Restrained node indices.
    pub nodes: BTreeSet<usize>,
    /// Fixed mask for `[ux, uy, uz, rx, ry, rz]`.
    pub fix_dofs: [bool; 6],
    /// Prescribed values `[ux, uy, uz, rx, ry, rz]` in millimeters and radians.
    pub prescribed: [f64; 6],
}

/// 6-DOF concentrated nodal force/moment load (`[Fx, Fy, Fz, Mx, My, Mz]` in `N` and `N*mm`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalLoad6 {
    /// Target node index.
    pub node: usize,
    /// Force `[Fx, Fy, Fz]` in N and moment `[Mx, My, Mz]` in `N*mm`.
    pub load: [f64; 6],
}

/// Static solution of a 6-DOF beam/shell structural model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeamShellStaticResult {
    /// Nodal generalized displacements `[ux, uy, uz, rx, ry, rz]` (mm and rad).
    pub displacements: Vec<[f64; 6]>,
    /// Maximum translational displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Global free-DOF equilibrium residual norm `||K_ff u_f - rhs||_2`.
    pub equilibrium_residual: f64,
}

fn transform_block_rot<const N: usize>(kl: &[[f64; N]; N], rot: &[[f64; 3]; 3]) -> [[f64; N]; N] {
    let n_blk = N / 3;
    let mut tmp = [[0.0_f64; N]; N];
    for r in 0..N {
        for blk in 0..n_blk {
            let off = blk * 3;
            for c_local in 0..3 {
                let mut sum = 0.0_f64;
                for k in 0..3 {
                    sum += kl[r][off + k] * rot[k][c_local];
                }
                tmp[r][off + c_local] = sum;
            }
        }
    }
    let mut kg = [[0.0_f64; N]; N];
    for blk in 0..n_blk {
        let off = blk * 3;
        for r_local in 0..3 {
            for c in 0..N {
                let mut sum = 0.0_f64;
                for k in 0..3 {
                    sum += rot[k][r_local] * tmp[off + k][c];
                }
                kg[off + r_local][c] = sum;
            }
        }
    }
    kg
}

fn beam3d_global_stiffness(
    nodes: &[[f64; 3]],
    elem: &Beam3dElement,
) -> Result<[[f64; 12]; 12], SimError> {
    if elem.nodes[0] >= nodes.len()
        || elem.nodes[1] >= nodes.len()
        || elem.nodes[0] == elem.nodes[1]
    {
        return Err(SimError::InvalidParameter(
            "Beam3dElement references invalid or duplicate nodes".to_string(),
        ));
    }
    if elem.youngs_modulus_mpa <= 0.0
        || elem.shear_modulus_mpa <= 0.0
        || elem.area_mm2 <= 0.0
        || elem.iy_mm4 <= 0.0
        || elem.iz_mm4 <= 0.0
        || elem.j_mm4 <= 0.0
    {
        return Err(SimError::InvalidParameter(
            "Beam3dElement material and section properties must be positive".to_string(),
        ));
    }
    let p0 = nodes[elem.nodes[0]];
    let p1 = nodes[elem.nodes[1]];
    let dx = sub3(p1, p0);
    let len = norm3(dx);
    if !len.is_finite() || len <= 1e-12 {
        return Err(SimError::InvalidParameter(
            "Beam3dElement has zero length".to_string(),
        ));
    }
    let ex = scale3(dx, len.recip());
    let mut ref_up = elem.ref_up;
    let ref_len = norm3(ref_up);
    if !ref_len.is_finite()
        || ref_len <= 1e-12
        || dot3(ex, scale3(ref_up, ref_len.recip())).abs() > 0.999
    {
        ref_up = if ex[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
    }
    let ey_raw = cross3(ref_up, ex);
    let ey = scale3(ey_raw, norm3(ey_raw).recip());
    let ez = cross3(ex, ey);
    let rot = [ex, ey, ez];

    let e = elem.youngs_modulus_mpa;
    let g = elem.shear_modulus_mpa;
    let l = len;
    let l2 = l * l;
    let l3 = l2 * l;

    let ea_l = e * elem.area_mm2 / l;
    let gj_l = g * elem.j_mm4 / l;

    let k12_z = 12.0 * e * elem.iz_mm4 / l3;
    let k6_z = 6.0 * e * elem.iz_mm4 / l2;
    let k4_z = 4.0 * e * elem.iz_mm4 / l;
    let k2_z = 2.0 * e * elem.iz_mm4 / l;

    let k12_y = 12.0 * e * elem.iy_mm4 / l3;
    let k6_y = 6.0 * e * elem.iy_mm4 / l2;
    let k4_y = 4.0 * e * elem.iy_mm4 / l;
    let k2_y = 2.0 * e * elem.iy_mm4 / l;

    let mut kl = [[0.0_f64; 12]; 12];
    // Axial (0, 6)
    kl[0][0] = ea_l;
    kl[0][6] = -ea_l;
    kl[6][0] = -ea_l;
    kl[6][6] = ea_l;
    // Torsion (3, 9)
    kl[3][3] = gj_l;
    kl[3][9] = -gj_l;
    kl[9][3] = -gj_l;
    kl[9][9] = gj_l;
    // Bending about local z: DOFs (v1=1, rz1=5, v2=7, rz2=11)
    kl[1][1] = k12_z;
    kl[1][5] = k6_z;
    kl[1][7] = -k12_z;
    kl[1][11] = k6_z;
    kl[5][1] = k6_z;
    kl[5][5] = k4_z;
    kl[5][7] = -k6_z;
    kl[5][11] = k2_z;
    kl[7][1] = -k12_z;
    kl[7][5] = -k6_z;
    kl[7][7] = k12_z;
    kl[7][11] = -k6_z;
    kl[11][1] = k6_z;
    kl[11][5] = k2_z;
    kl[11][7] = -k6_z;
    kl[11][11] = k4_z;
    // Bending about local y: DOFs (w1=2, ry1=4, w2=8, ry2=10), with dw/dx = -ry
    kl[2][2] = k12_y;
    kl[2][4] = -k6_y;
    kl[2][8] = -k12_y;
    kl[2][10] = -k6_y;
    kl[4][2] = -k6_y;
    kl[4][4] = k4_y;
    kl[4][8] = k6_y;
    kl[4][10] = k2_y;
    kl[8][2] = -k12_y;
    kl[8][4] = k6_y;
    kl[8][8] = k12_y;
    kl[8][10] = k6_y;
    kl[10][2] = -k6_y;
    kl[10][4] = k2_y;
    kl[10][8] = k6_y;
    kl[10][10] = k4_y;

    // K_global = T^T * K_local * T, where T has 4 diagonal 3x3 blocks equal to rot.
    Ok(transform_block_rot(&kl, &rot))
}

fn dkt_beta_nodal_maps(xy: [[f64; 2]; 3]) -> ([[f64; 9]; 6], [[f64; 9]; 6]) {
    // 6-node quadratic triangle representation of (beta_x, beta_y) = (dw/dx, dw/dy)
    // in terms of 9 bending DOFs: [w0, rx0, ry0, w1, rx1, ry1, w2, rx2, ry2].
    // At corners: beta_x = -ry, beta_y = +rx.
    let mut bx = [[0.0_f64; 9]; 6];
    let mut by = [[0.0_f64; 9]; 6];
    for m in 0..3 {
        bx[m][3 * m + 2] = -1.0;
        by[m][3 * m + 1] = 1.0;
    }

    // Midside nodes: 3 on edge (1, 2), 4 on edge (2, 0), 5 on edge (0, 1).
    let edges = [(1usize, 2usize, 3usize), (2, 0, 4), (0, 1, 5)];
    for (i, j, mid) in edges {
        let dx = xy[j][0] - xy[i][0];
        let dy = xy[j][1] - xy[i][1];
        let len = (dx * dx + dy * dy).sqrt();
        let c = dx / len;
        let s = dy / len;
        // beta_t(mid) = 1.5/L * (w_j - w_i) - 0.25 * (beta_t(i) + beta_t(j))
        // beta_n(mid) = 0.5 * (beta_n(i) + beta_n(j))
        // beta_x(mid) = c * beta_t(mid) - s * beta_n(mid)
        // beta_y(mid) = s * beta_t(mid) + c * beta_n(mid)
        let mut bt = [0.0_f64; 9];
        let mut bn = [0.0_f64; 9];
        bt[3 * j] += 1.5 / len;
        bt[3 * i] -= 1.5 / len;
        for node in [i, j] {
            for col in 0..9 {
                let bt_n = c * bx[node][col] + s * by[node][col];
                let bn_n = -s * bx[node][col] + c * by[node][col];
                bt[col] -= 0.25 * bt_n;
                bn[col] += 0.5 * bn_n;
            }
        }
        for col in 0..9 {
            bx[mid][col] = c * bt[col] - s * bn[col];
            by[mid][col] = s * bt[col] + c * bn[col];
        }
    }
    (bx, by)
}

pub(crate) fn dkt_bending_stiffness_local(
    xy: [[f64; 2]; 3],
    thickness_mm: f64,
    youngs_modulus_mpa: f64,
    poisson_ratio: f64,
) -> [[f64; 9]; 9] {
    let x10 = xy[1][0] - xy[0][0];
    let y10 = xy[1][1] - xy[0][1];
    let x20 = xy[2][0] - xy[0][0];
    let y20 = xy[2][1] - xy[0][1];
    let det = x10 * y20 - x20 * y10;
    let area = 0.5 * det.abs();
    let inv_det = det.recip();

    // Inverse Jacobian mapping (d/dxi, d/deta) -> (d/dx, d/dy):
    // d/dx = (y20 * d/dxi - y10 * d/deta) / det
    // d/dy = (-x20 * d/dxi + x10 * d/deta) / det
    let (bx_map, by_map) = dkt_beta_nodal_maps(xy);
    let d_flex =
        youngs_modulus_mpa * thickness_mm.powi(3) / (12.0 * (1.0 - poisson_ratio * poisson_ratio));
    let db = [
        [d_flex, d_flex * poisson_ratio, 0.0],
        [d_flex * poisson_ratio, d_flex, 0.0],
        [0.0, 0.0, d_flex * 0.5 * (1.0 - poisson_ratio)],
    ];

    // 3-point Hammer quadrature exact for degree-2 polynomials on triangle.
    let gps = [
        (1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0),
    ];
    let w_gp = area / 3.0;
    let mut kb = [[0.0_f64; 9]; 9];

    for (xi, eta) in gps {
        let l1 = 1.0 - xi - eta;
        let l2 = xi;
        let l3 = eta;
        // Derivatives of 6 quadratic shape functions w.r.t. xi and eta
        let dn_dxi = [
            -(4.0 * l1 - 1.0),
            4.0 * l2 - 1.0,
            0.0,
            4.0 * l3,
            -4.0 * l3,
            4.0 * (l1 - l2),
        ];
        let dn_deta = [
            -(4.0 * l1 - 1.0),
            0.0,
            4.0 * l3 - 1.0,
            4.0 * l2,
            4.0 * (l1 - l3),
            -4.0 * l2,
        ];

        let mut dn_dx = [0.0_f64; 6];
        let mut dn_dy = [0.0_f64; 6];
        for p in 0..6 {
            dn_dx[p] = (y20 * dn_dxi[p] - y10 * dn_deta[p]) * inv_det;
            dn_dy[p] = (-x20 * dn_dxi[p] + x10 * dn_deta[p]) * inv_det;
        }

        // B_b (3 x 9): [d(beta_x)/dx, d(beta_y)/dy, d(beta_x)/dy + d(beta_y)/dx]
        let mut bb = [[0.0_f64; 9]; 3];
        for col in 0..9 {
            let mut dbx_dx = 0.0_f64;
            let mut dbx_dy = 0.0_f64;
            let mut dby_dx = 0.0_f64;
            let mut dby_dy = 0.0_f64;
            for p in 0..6 {
                dbx_dx += dn_dx[p] * bx_map[p][col];
                dbx_dy += dn_dy[p] * bx_map[p][col];
                dby_dx += dn_dx[p] * by_map[p][col];
                dby_dy += dn_dy[p] * by_map[p][col];
            }
            bb[0][col] = dbx_dx;
            bb[1][col] = dby_dy;
            bb[2][col] = dbx_dy + dby_dx;
        }

        let mut dbb = [[0.0_f64; 9]; 3];
        for r in 0..3 {
            for col in 0..9 {
                dbb[r][col] = db[r][0] * bb[0][col] + db[r][1] * bb[1][col] + db[r][2] * bb[2][col];
            }
        }
        for i in 0..9 {
            for j in 0..9 {
                let val = bb[0][i] * dbb[0][j] + bb[1][i] * dbb[1][j] + bb[2][i] * dbb[2][j];
                kb[i][j] += w_gp * val;
            }
        }
    }
    kb
}

type ShellStiffnessGeom = ([[f64; 18]; 18], [f64; 3], f64);

fn shell_tri3_global_stiffness_and_normal(
    nodes: &[[f64; 3]],
    elem: &ShellTri3Element,
) -> Result<ShellStiffnessGeom, SimError> {
    if elem.nodes.iter().any(|&n| n >= nodes.len())
        || elem.nodes[0] == elem.nodes[1]
        || elem.nodes[1] == elem.nodes[2]
        || elem.nodes[2] == elem.nodes[0]
    {
        return Err(SimError::InvalidParameter(
            "ShellTri3Element references invalid or duplicate nodes".to_string(),
        ));
    }
    if elem.thickness_mm <= 0.0
        || elem.youngs_modulus_mpa <= 0.0
        || elem.poisson_ratio <= -1.0
        || elem.poisson_ratio >= 0.5
    {
        return Err(SimError::InvalidParameter(
            "ShellTri3Element thickness, modulus, or Poisson ratio out of bounds".to_string(),
        ));
    }
    let p0 = nodes[elem.nodes[0]];
    let p1 = nodes[elem.nodes[1]];
    let p2 = nodes[elem.nodes[2]];
    let v10 = sub3(p1, p0);
    let v20 = sub3(p2, p0);
    let n_raw = cross3(v10, v20);
    let two_a = norm3(n_raw);
    if !two_a.is_finite() || two_a <= 1e-12 {
        return Err(SimError::InvalidParameter(
            "ShellTri3Element is degenerate (zero area)".to_string(),
        ));
    }
    let area = 0.5 * two_a;
    let e3 = scale3(n_raw, two_a.recip());
    let e1 = scale3(v10, norm3(v10).recip());
    let e2 = cross3(e3, e1);
    let rot = [e1, e2, e3];

    let xy = [
        [0.0, 0.0],
        [dot3(v10, e1), dot3(v10, e2)],
        [dot3(v20, e1), dot3(v20, e2)],
    ];

    let mut kl = [[0.0_f64; 18]; 18];

    // 1. CST membrane stiffness (local u, v at each corner)
    let dm_fac = elem.youngs_modulus_mpa * elem.thickness_mm
        / (1.0 - elem.poisson_ratio * elem.poisson_ratio);
    let dm = [
        [dm_fac, dm_fac * elem.poisson_ratio, 0.0],
        [dm_fac * elem.poisson_ratio, dm_fac, 0.0],
        [0.0, 0.0, dm_fac * 0.5 * (1.0 - elem.poisson_ratio)],
    ];
    let b_y = [
        xy[1][1] - xy[2][1],
        xy[2][1] - xy[0][1],
        xy[0][1] - xy[1][1],
    ];
    let c_x = [
        xy[2][0] - xy[1][0],
        xy[0][0] - xy[2][0],
        xy[1][0] - xy[0][0],
    ];
    let inv_2a = (2.0 * area).recip();
    let mut bm = [[0.0_f64; 6]; 3];
    for a in 0..3 {
        bm[0][2 * a] = b_y[a] * inv_2a;
        bm[1][2 * a + 1] = c_x[a] * inv_2a;
        bm[2][2 * a] = c_x[a] * inv_2a;
        bm[2][2 * a + 1] = b_y[a] * inv_2a;
    }
    let mem_dofs = [0usize, 1, 6, 7, 12, 13];
    for i in 0..6 {
        for j in 0..6 {
            let mut val = 0.0_f64;
            for r in 0..3 {
                let d_bm = dm[r][0] * bm[0][j] + dm[r][1] * bm[1][j] + dm[r][2] * bm[2][j];
                val += bm[r][i] * d_bm;
            }
            kl[mem_dofs[i]][mem_dofs[j]] += area * val;
        }
    }

    // 2. DKT plate bending stiffness (local w, rx, ry at each corner)
    let kb = dkt_bending_stiffness_local(
        xy,
        elem.thickness_mm,
        elem.youngs_modulus_mpa,
        elem.poisson_ratio,
    );
    let bend_dofs = [2usize, 3, 4, 8, 9, 10, 14, 15, 16];
    for i in 0..9 {
        for j in 0..9 {
            kl[bend_dofs[i]][bend_dofs[j]] += kb[i][j];
        }
    }

    // 3. Drilling rotational stabilization (local rz at each corner)
    let k_drill = 1e-4 * elem.youngs_modulus_mpa * elem.thickness_mm * area;
    for rz_dof in [5usize, 11, 17] {
        kl[rz_dof][rz_dof] += k_drill;
    }

    // Transform 18x18 K_local to global K_global = T^T * K_local * T (6 diagonal 3x3 blocks of rot).
    let kg = transform_block_rot(&kl, &rot);

    Ok((kg, e3, area))
}

/// Solves a static 6-DOF structural model containing 3D Euler-Bernoulli beams and/or
/// DKT triangular shell elements via `numr`'s direct/sparse linear solver.
#[allow(clippy::too_many_arguments)]
pub fn solve_beam_shell_static<R>(
    client: &R::Client,
    nodes: &[[f64; 3]],
    beams: &[Beam3dElement],
    shells: &[ShellTri3Element],
    bcs: &[DirichletBc6],
    loads: &[NodalLoad6],
    shell_pressures: &[ShellPressureLoad],
    dtype: DType,
) -> Result<BeamShellStaticResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if nodes.is_empty() {
        return Err(SimError::InvalidParameter(
            "beam/shell model requires at least one node".to_string(),
        ));
    }
    if beams.is_empty() && shells.is_empty() {
        return Err(SimError::InvalidParameter(
            "beam/shell model requires at least one beam or shell element".to_string(),
        ));
    }

    let n_nodes = nodes.len();
    let n_dof = n_nodes * 6;
    let mut k_builder = CsrBuilder::new(n_dof, n_dof);
    let mut f_global = vec![0.0_f64; n_dof];

    for beam in beams {
        let kg = beam3d_global_stiffness(nodes, beam)?;
        let dofs = [
            6 * beam.nodes[0],
            6 * beam.nodes[0] + 1,
            6 * beam.nodes[0] + 2,
            6 * beam.nodes[0] + 3,
            6 * beam.nodes[0] + 4,
            6 * beam.nodes[0] + 5,
            6 * beam.nodes[1],
            6 * beam.nodes[1] + 1,
            6 * beam.nodes[1] + 2,
            6 * beam.nodes[1] + 3,
            6 * beam.nodes[1] + 4,
            6 * beam.nodes[1] + 5,
        ];
        for (i, &gr) in dofs.iter().enumerate() {
            for (j, &gc) in dofs.iter().enumerate() {
                k_builder.add(gr, gc, kg[i][j]);
            }
        }
    }

    let mut shell_geom = Vec::with_capacity(shells.len());
    for shell in shells {
        let (kg, normal, area) = shell_tri3_global_stiffness_and_normal(nodes, shell)?;
        shell_geom.push((normal, area));
        let mut dofs = [0usize; 18];
        for (a, &ni) in shell.nodes.iter().enumerate() {
            for d in 0..6 {
                dofs[6 * a + d] = 6 * ni + d;
            }
        }
        for (i, &gr) in dofs.iter().enumerate() {
            for (j, &gc) in dofs.iter().enumerate() {
                k_builder.add(gr, gc, kg[i][j]);
            }
        }
    }

    for load in loads {
        if load.node >= n_nodes {
            return Err(SimError::InvalidParameter(format!(
                "NodalLoad6 references node {} >= {n_nodes}",
                load.node
            )));
        }
        for d in 0..6 {
            if !load.load[d].is_finite() {
                return Err(SimError::InvalidParameter(
                    "NodalLoad6 contains non-finite load component".to_string(),
                ));
            }
            f_global[6 * load.node + d] += load.load[d];
        }
    }

    for sp in shell_pressures {
        if sp.shell_index >= shells.len() {
            return Err(SimError::InvalidParameter(format!(
                "ShellPressureLoad references shell {} >= {}",
                sp.shell_index,
                shells.len()
            )));
        }
        if !sp.pressure_mpa.is_finite() {
            return Err(SimError::InvalidParameter(
                "ShellPressureLoad contains non-finite pressure".to_string(),
            ));
        }
        let shell = &shells[sp.shell_index];
        let (normal, area) = shell_geom[sp.shell_index];
        let nodal_force = sp.pressure_mpa * area / 3.0;
        for &ni in &shell.nodes {
            for d in 0..3 {
                f_global[6 * ni + d] += nodal_force * normal[d];
            }
        }
    }

    let mut fixed = vec![false; n_dof];
    let mut prescribed = vec![0.0_f64; n_dof];
    for bc in bcs {
        for &val in &bc.prescribed {
            if !val.is_finite() {
                return Err(SimError::InvalidParameter(
                    "DirichletBc6 contains non-finite prescribed value".to_string(),
                ));
            }
        }
        for &ni in &bc.nodes {
            if ni >= n_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "DirichletBc6 references node {ni} >= {n_nodes}"
                )));
            }
            for d in 0..6 {
                if bc.fix_dofs[d] {
                    fixed[6 * ni + d] = true;
                    prescribed[6 * ni + d] = bc.prescribed[d];
                }
            }
        }
    }

    let mut free = Vec::new();
    let mut cons = Vec::new();
    let mut u_c = Vec::new();
    for g in 0..n_dof {
        if fixed[g] {
            cons.push(g);
            u_c.push(prescribed[g]);
        } else {
            free.push(g);
        }
    }

    let k_global = k_builder.build();
    let (full_u, eq_res) = solve_partitioned_static::<R>(
        client, &k_global, &f_global, &free, &cons, &u_c, n_dof, dtype,
    )?;
    check_finite_slice(&full_u, "beam/shell displacement vector")?;

    let mut displacements = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let base = 6 * ni;
        let u = [
            full_u[base],
            full_u[base + 1],
            full_u[base + 2],
            full_u[base + 3],
            full_u[base + 4],
            full_u[base + 5],
        ];
        let trans_mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        max_displacement_mm = max_displacement_mm.max(trans_mag);
        displacements.push(u);
    }

    Ok(BeamShellStaticResult {
        displacements,
        max_displacement_mm,
        equilibrium_residual: eq_res,
    })
}

// ============================================================================
// 4. J2 von Mises Elastoplasticity (Newton-Raphson Radial Return Mapping)
// ============================================================================

/// Bilinear isotropic-hardening J2 von Mises elastoplastic material model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlasticMaterial {
    /// Underlying linear elastic isotropic properties (`E`, `nu`, `rho`, `k`).
    pub elastic: IsotropicMaterial,
    /// Initial uniaxial yield stress `sigma_y` in MPa (`> 0`).
    pub yield_stress_mpa: f64,
    /// Post-yield uniaxial tangent modulus `E_t` in MPa (`0 <= E_t < E`).
    pub tangent_modulus_mpa: f64,
}

impl PlasticMaterial {
    /// Validates elastic and plastic hardening parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        self.elastic.validate()?;
        if !self.yield_stress_mpa.is_finite() || self.yield_stress_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "yield_stress_mpa must be finite and > 0, got {}",
                self.yield_stress_mpa
            )));
        }
        if !self.tangent_modulus_mpa.is_finite()
            || self.tangent_modulus_mpa < 0.0
            || self.tangent_modulus_mpa >= self.elastic.youngs_modulus_mpa
        {
            return Err(SimError::InvalidParameter(format!(
                "tangent_modulus_mpa must lie in [0, E), got {} (E = {})",
                self.tangent_modulus_mpa, self.elastic.youngs_modulus_mpa
            )));
        }
        Ok(())
    }

    /// Computes isotropic linear plastic hardening modulus `H = E * E_t / (E - E_t)` in MPa.
    #[must_use]
    pub fn hardening_modulus_mpa(&self) -> f64 {
        let e = self.elastic.youngs_modulus_mpa;
        let et = self.tangent_modulus_mpa;
        e * et / (e - et)
    }
}

/// Configuration for incremental Newton-Raphson elastoplasticity solves.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ElastoplasticConfig {
    /// Number of equal load increments from `0` to `1` (`>= 1`).
    pub num_load_steps: usize,
    /// Maximum Newton-Raphson iterations per load step (`>= 1`).
    pub max_nr_iterations: usize,
    /// Relative free-DOF equilibrium residual tolerance (`> 0`).
    pub tol: f64,
}

impl Default for ElastoplasticConfig {
    fn default() -> Self {
        Self {
            num_load_steps: 10,
            max_nr_iterations: 25,
            tol: 1e-8,
        }
    }
}

/// Convergence summary for a single load increment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoadStepSummary {
    /// Load factor `lambda` in `(0, 1]`.
    pub load_factor: f64,
    /// Newton-Raphson iterations used in this load step.
    pub nr_iterations: usize,
    /// Final free-DOF residual norm at convergence.
    pub residual_norm: f64,
    /// Maximum nodal displacement magnitude at this step in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element von Mises stress at this step in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum accumulated equivalent plastic strain at this step.
    pub max_plastic_strain: f64,
}

/// Final elastoplastic structural FEA results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElastoplasticFeaResult {
    /// Final nodal displacements `[ux, uy, uz]` in millimeters.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Final element von Mises equivalent stress in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Final element accumulated equivalent plastic strain `alpha`.
    pub element_equivalent_plastic_strain: Vec<f64>,
    /// Final representative element Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in MPa.
    pub element_cauchy_stress_mpa: Vec<[f64; 6]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum equivalent plastic strain across all elements.
    pub max_plastic_strain: f64,
    /// Load-step convergence history.
    pub load_step_history: Vec<LoadStepSummary>,
    /// True if all load steps converged within `max_nr_iterations`.
    pub converged: bool,
}

#[derive(Debug, Clone, Copy)]
struct GaussPlasticState {
    eps_p: [f64; 6],
    alpha: f64,
}

impl Default for GaussPlasticState {
    fn default() -> Self {
        Self {
            eps_p: [0.0; 6],
            alpha: 0.0,
        }
    }
}

/// Exact J2 von Mises radial return-mapping update with consistent algorithmic tangent `D_alg`.
fn j2_radial_return(
    eps_total: [f64; 6],
    prev: GaussPlasticState,
    d_elastic: &[[f64; 6]; 6],
    e_mpa: f64,
    nu: f64,
    sigma_y: f64,
    h_mod: f64,
) -> ([f64; 6], [[f64; 6]; 6], GaussPlasticState) {
    let mut eps_e = [0.0_f64; 6];
    for k in 0..6 {
        eps_e[k] = eps_total[k] - prev.eps_p[k];
    }
    let mut sig_tr = [0.0_f64; 6];
    for r in 0..6 {
        let mut s = 0.0_f64;
        for c in 0..6 {
            s += d_elastic[r][c] * eps_e[c];
        }
        sig_tr[r] = s;
    }

    let p = (sig_tr[0] + sig_tr[1] + sig_tr[2]) / 3.0;
    let s_tr = [
        sig_tr[0] - p,
        sig_tr[1] - p,
        sig_tr[2] - p,
        sig_tr[3],
        sig_tr[4],
        sig_tr[5],
    ];
    let s_norm_sq = s_tr[0] * s_tr[0]
        + s_tr[1] * s_tr[1]
        + s_tr[2] * s_tr[2]
        + 2.0 * (s_tr[3] * s_tr[3] + s_tr[4] * s_tr[4] + s_tr[5] * s_tr[5]);
    let q_tr = (1.5 * s_norm_sq).sqrt();
    let yield_curr = sigma_y + h_mod * prev.alpha;
    let f_tr = q_tr - yield_curr;

    if f_tr <= 0.0 || q_tr <= 1e-18 {
        return (sig_tr, *d_elastic, prev);
    }

    let g = e_mpa / (2.0 * (1.0 + nu));
    let k_bulk = e_mpa / (3.0 * (1.0 - 2.0 * nu));
    let d_gamma = f_tr / (3.0 * g + h_mod);
    let alpha_new = prev.alpha + d_gamma;

    let factor = 1.0 - (3.0 * g * d_gamma) / q_tr;
    let sig_new = [
        p + factor * s_tr[0],
        p + factor * s_tr[1],
        p + factor * s_tr[2],
        factor * s_tr[3],
        factor * s_tr[4],
        factor * s_tr[5],
    ];

    let flow_scale = 1.5 * d_gamma / q_tr;
    let eps_p_new = [
        prev.eps_p[0] + flow_scale * s_tr[0],
        prev.eps_p[1] + flow_scale * s_tr[1],
        prev.eps_p[2] + flow_scale * s_tr[2],
        prev.eps_p[3] + 2.0 * flow_scale * s_tr[3],
        prev.eps_p[4] + 2.0 * flow_scale * s_tr[4],
        prev.eps_p[5] + 2.0 * flow_scale * s_tr[5],
    ];

    // Consistent algorithmic tangent in Voigt notation [xx, yy, zz, xy, yz, xz]:
    // D_alg = K * (1 x 1) + 2*G*theta * I_dev - 2*G*theta_bar * (n_hat x n_hat)
    let s_norm = s_norm_sq.sqrt();
    let n_hat = [
        s_tr[0] / s_norm,
        s_tr[1] / s_norm,
        s_tr[2] / s_norm,
        s_tr[3] / s_norm,
        s_tr[4] / s_norm,
        s_tr[5] / s_norm,
    ];
    let theta = factor;
    let theta_bar = (1.0 + h_mod / (3.0 * g)).recip() - (1.0 - theta);
    let two_g_theta = 2.0 * g * theta;
    let two_g_theta_bar = 2.0 * g * theta_bar;

    let mut d_alg = [[0.0_f64; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            let vol = if r < 3 && c < 3 { k_bulk } else { 0.0 };
            let i_dev = if r < 3 && c < 3 {
                (if r == c { 1.0 } else { 0.0 }) - (1.0 / 3.0)
            } else if r == c {
                0.5
            } else {
                0.0
            };
            d_alg[r][c] = vol + two_g_theta * i_dev - two_g_theta_bar * n_hat[r] * n_hat[c];
        }
    }

    (
        sig_new,
        d_alg,
        GaussPlasticState {
            eps_p: eps_p_new,
            alpha: alpha_new,
        },
    )
}

/// Solves a quasi-static 3D `Tet4`/`Tet10` elastoplastic FEA problem with J2 von Mises
/// bilinear isotropic hardening via incremental Newton-Raphson radial return mapping.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_elastoplastic<R>(
    client: &R::Client,
    mesh: &TetMesh,
    material: &PlasticMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: &ElastoplasticConfig,
    dtype: DType,
) -> Result<ElastoplasticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    material.validate()?;
    check_boundary_conditions(mesh.nodes.len(), bcs)?;
    if config.num_load_steps == 0
        || config.max_nr_iterations == 0
        || !config.tol.is_finite()
        || config.tol <= 0.0
    {
        return Err(SimError::InvalidParameter(
            "ElastoplasticConfig requires num_load_steps >= 1, max_nr_iterations >= 1, and tol > 0"
                .to_string(),
        ));
    }

    let d_elastic = material.elastic.elasticity_matrix()?;
    let e_mpa = material.elastic.youngs_modulus_mpa;
    let nu = material.elastic.poisson_ratio;
    let sigma_y = material.yield_stress_mpa;
    let h_mod = material.hardening_modulus_mpa();

    let f_ext_full = assemble_structural_loads(mesh, loads, tractions)?;
    let (fixed_mask, prescribed) = collect_dirichlet_maps(mesh.nodes.len(), bcs)?;
    let (free, cons, u_c_full) = partition_structural_dofs(&fixed_mask, &prescribed);
    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let n_elem = mesh.elements.len();
    let gp_per_elem = match mesh.order {
        ElementOrder::Tet4 => 1usize,
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => 4usize,
    };

    let mut committed_states = vec![GaussPlasticState::default(); n_elem * gp_per_elem];
    let mut trial_states = committed_states.clone();
    let mut full_u = vec![0.0_f64; n_dof];
    let mut elem_vm = vec![0.0_f64; n_elem];
    let mut elem_alpha = vec![0.0_f64; n_elem];
    let mut elem_stress = vec![[0.0_f64; 6]; n_elem];

    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];
    let mut b_buf = vec![0.0_f64; 6 * max_edof];
    let mut ke_buf = vec![0.0_f64; max_edof * max_edof];
    let global_to_free = build_global_to_free_map(n_dof, &free);
    let mut f_target = vec![0.0_f64; n_dof];
    let mut f_int = vec![0.0_f64; n_dof];
    let mut rhs_f = vec![0.0_f64; free.len()];

    let mut history = Vec::with_capacity(config.num_load_steps);
    let mut all_converged = true;

    for step in 1..=config.num_load_steps {
        let lambda = (step as f64) / (config.num_load_steps as f64);
        for (&g, &val) in cons.iter().zip(u_c_full.iter()) {
            full_u[g] = lambda * val;
        }
        for (dst, &f) in f_target.iter_mut().zip(f_ext_full.iter()) {
            *dst = lambda * f;
        }
        let f_free_norm = free
            .iter()
            .map(|&g| f_target[g] * f_target[g])
            .sum::<f64>()
            .sqrt();
        let res_scale = f_free_norm.max(1.0);

        let mut step_converged = false;
        let mut nr_iters = 0usize;
        let mut final_res_norm = 0.0_f64;

        for nr in 0..config.max_nr_iterations {
            nr_iters = nr + 1;
            let mut k_builder = CsrBuilder::new(n_dof, n_dof);
            f_int.fill(0.0);

            for (ei, elem) in mesh.elements.iter().enumerate() {
                let nen = elem.len();
                let edof = nen * 3;
                gather_elem_u(elem, &full_u, &mut u_e[..edof]);
                let b_slice = &mut b_buf[..6 * edof];
                let ke_slice = &mut ke_buf[..edof * edof];
                ke_slice.fill(0.0);

                match mesh.order {
                    ElementOrder::Tet4 => {
                        let (vol, grads) = tet4_linear_grads(&[
                            mesh.nodes[elem[0]],
                            mesh.nodes[elem[1]],
                            mesh.nodes[elem[2]],
                            mesh.nodes[elem[3]],
                        ])?;
                        b_matrix_at_grads(&grads, b_slice);
                        let eps = strain_from_b(b_slice, &u_e[..edof], edof);
                        let (sig, d_alg, st_new) = j2_radial_return(
                            eps,
                            committed_states[ei],
                            &d_elastic,
                            e_mpa,
                            nu,
                            sigma_y,
                            h_mod,
                        );
                        trial_states[ei] = st_new;
                        elem_vm[ei] = von_mises_stress(sig);
                        elem_alpha[ei] = st_new.alpha;
                        elem_stress[ei] = sig;

                        add_bt_d_b(b_slice, &d_alg, vol, edof, ke_slice);
                        accumulate_internal_force(b_slice, &sig, vol, elem, &mut f_int);
                    }
                    ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                        let coords = gather_tet10_coords(&mesh.nodes, elem);
                        let mut max_vm = 0.0_f64;
                        let mut max_al = 0.0_f64;
                        let mut avg_sig = [0.0_f64; 6];
                        for (gp, (l, w_ref)) in tet_gauss4().iter().enumerate() {
                            let (det_j, _, grads) = tet10_eval_jacobian(&coords, *l);
                            let dv = det_j * w_ref;
                            b_matrix_at_grads(&grads, b_slice);
                            let eps = strain_from_b(b_slice, &u_e[..edof], edof);
                            let idx = ei * 4 + gp;
                            let (sig, d_alg, st_new) = j2_radial_return(
                                eps,
                                committed_states[idx],
                                &d_elastic,
                                e_mpa,
                                nu,
                                sigma_y,
                                h_mod,
                            );
                            trial_states[idx] = st_new;
                            max_vm = max_vm.max(von_mises_stress(sig));
                            max_al = max_al.max(st_new.alpha);
                            for k in 0..6 {
                                avg_sig[k] += 0.25 * sig[k];
                            }
                            add_bt_d_b(b_slice, &d_alg, dv, edof, ke_slice);
                            accumulate_internal_force(b_slice, &sig, dv, elem, &mut f_int);
                        }
                        elem_vm[ei] = max_vm;
                        elem_alpha[ei] = max_al;
                        elem_stress[ei] = avg_sig;
                    }
                }

                // Symmetrize ke_slice upper-to-lower and scatter into global CSR builder.
                symmetrize_upper_to_lower(ke_slice, edof);
                scatter_element_matrix_csr(elem, ke_slice, 1.0, 3, &mut k_builder);
            }

            for (dst, &g) in rhs_f.iter_mut().zip(free.iter()) {
                *dst = f_target[g] - f_int[g];
            }
            final_res_norm = rhs_f.iter().map(|v| v * v).sum::<f64>().sqrt();
            if final_res_norm <= config.tol * res_scale {
                step_converged = true;
                break;
            }

            let k_t = k_builder.build();
            let k_ff = k_t.extract_principal_submatrix(&free, &global_to_free);
            let du_f = solve_spd_csr_numr::<R>(client, &k_ff, &rhs_f, dtype)?;
            check_finite_slice(&du_f, "elastoplastic Newton-Raphson increment")?;
            for (&g, &du) in free.iter().zip(du_f.iter()) {
                full_u[g] += du;
            }
        }

        if !step_converged {
            all_converged = false;
        }
        committed_states.copy_from_slice(&trial_states);

        let mut step_max_u = 0.0_f64;
        for ni in 0..n_nodes {
            step_max_u = step_max_u.max(norm3([
                full_u[3 * ni],
                full_u[3 * ni + 1],
                full_u[3 * ni + 2],
            ]));
        }
        history.push(LoadStepSummary {
            load_factor: lambda,
            nr_iterations: nr_iters,
            residual_norm: final_res_norm,
            max_displacement_mm: step_max_u,
            max_von_mises_mpa: elem_vm.iter().copied().fold(0.0_f64, f64::max),
            max_plastic_strain: elem_alpha.iter().copied().fold(0.0_f64, f64::max),
        });
    }

    let (displacements_mm, max_displacement_mm) = extract_displacements_mm(&full_u, n_nodes);

    Ok(ElastoplasticFeaResult {
        displacements_mm,
        max_displacement_mm,
        max_von_mises_mpa: elem_vm.iter().copied().fold(0.0_f64, f64::max),
        max_plastic_strain: elem_alpha.iter().copied().fold(0.0_f64, f64::max),
        element_von_mises_mpa: elem_vm,
        element_equivalent_plastic_strain: elem_alpha,
        element_cauchy_stress_mpa: elem_stress,
        load_step_history: history,
        converged: all_converged,
    })
}

fn accumulate_internal_force(
    b: &[f64],
    sig: &[f64; 6],
    dv: f64,
    elem: &[usize],
    f_int: &mut [f64],
) {
    let edof = elem.len() * 3;
    for (a, &na) in elem.iter().enumerate() {
        for d in 0..3 {
            let c = 3 * a + d;
            let mut val = 0.0_f64;
            for (r, &sr) in sig.iter().enumerate() {
                val += b[r * edof + c] * sr;
            }
            f_int[3 * na + d] += dv * val;
        }
    }
}
