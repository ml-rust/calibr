//! Nonlinear tetrahedral FEA solvers: J2 von Mises elastoplasticity with consistent
//! radial-return tangent mapping and frictionless active-set penalty contact against rigid planes.

use std::collections::BTreeSet;

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, SimError, check_finite_slice, check_float_dtype, dot3, norm3, scale3,
    solve_spd_csr_with_preconditioner, sub3,
};
use crate::fea::{
    DirichletBc, IsotropicMaterial, NodalLoad, SparsePreconditioner, SurfaceTraction, add_bt_d_b,
    assemble_structural_loads, assemble_tet_stiffness_csr, b_matrix_at_grads,
    check_boundary_conditions, collect_dirichlet_maps, gather_elem_u, partition_structural_dofs,
    recover_tet_stresses, tet4_linear_grads, validate_mesh_for_fea, von_mises_stress,
};
use crate::mesher::{ElementOrder, TetMesh, tet_gauss4, tet10_eval_jacobian};

/// Isotropic-hardening J2 von Mises elastoplastic material model parameterized by
/// initial yield stress `sigma_y` and isotropic plastic hardening modulus `H`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlasticMaterial {
    /// Underlying linear elastic isotropic properties (`E`, `nu`, `rho`, `k`).
    pub elastic: IsotropicMaterial,
    /// Initial uniaxial yield stress `sigma_y` in MPa (`> 0`).
    pub yield_stress_mpa: f64,
    /// Isotropic linear plastic hardening modulus `H = d(sigma_y)/d(eps_p)` in MPa (`>= 0`).
    pub hardening_modulus_mpa: f64,
}

impl PlasticMaterial {
    /// Validates elastic and plastic parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        self.elastic.validate()?;
        if !self.yield_stress_mpa.is_finite() || self.yield_stress_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "yield_stress_mpa must be finite and > 0, got {}",
                self.yield_stress_mpa
            )));
        }
        if !self.hardening_modulus_mpa.is_finite() || self.hardening_modulus_mpa < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "hardening_modulus_mpa must be finite and >= 0, got {}",
                self.hardening_modulus_mpa
            )));
        }
        Ok(())
    }
}

/// Configuration for incremental Newton-Raphson nonlinear FEA solvers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonlinearSolverConfig {
    /// Number of equal load increments from `0` to `1` (`>= 1`).
    pub load_steps: usize,
    /// Maximum Newton-Raphson iterations per load step or contact solve (`>= 1`).
    pub max_newton_iterations: usize,
    /// Relative free-DOF equilibrium residual tolerance (`> 0`).
    pub tolerance: f64,
    /// Sparse preconditioner passed to `numr` conjugate gradient for tangent solves.
    #[serde(default)]
    pub preconditioner: SparsePreconditioner,
}

impl Default for NonlinearSolverConfig {
    fn default() -> Self {
        Self {
            load_steps: 10,
            max_newton_iterations: 25,
            tolerance: 1e-8,
            preconditioner: SparsePreconditioner::Jacobi,
        }
    }
}

impl NonlinearSolverConfig {
    /// Validates step count, iteration cap, and convergence tolerance.
    pub fn validate(&self) -> Result<(), SimError> {
        if self.load_steps == 0 {
            return Err(SimError::InvalidParameter(
                "NonlinearSolverConfig load_steps must be >= 1".to_string(),
            ));
        }
        if self.max_newton_iterations == 0 {
            return Err(SimError::InvalidParameter(
                "NonlinearSolverConfig max_newton_iterations must be >= 1".to_string(),
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "NonlinearSolverConfig tolerance must be finite and > 0, got {}",
                self.tolerance
            )));
        }
        Ok(())
    }
}

/// Final results and convergence diagnostics of a J2 elastoplastic FEA solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElastoPlasticResult {
    /// Final nodal displacements `[ux, uy, uz]` in millimeters.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Representative element von Mises equivalent stress in MPa.
    pub von_mises_mpa: Vec<f64>,
    /// Accumulated element equivalent plastic strain `eps_p`.
    pub equivalent_plastic_strain: Vec<f64>,
    /// Maximum accumulated equivalent plastic strain across all elements.
    pub max_equivalent_plastic_strain: f64,
    /// Maximum element von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Final free-DOF equilibrium residual norm recorded at each load step.
    pub load_step_residuals: Vec<f64>,
    /// `true` when every load step converged within `max_newton_iterations`.
    pub converged: bool,
}

/// Rigid frictionless contact half-space defined by a point and outward admissible unit normal.
///
/// Nodes with signed gap `g = (x - origin_mm) . normal < 0` experience normal penalty restoring
/// force `k_penalty * (-g) * normal`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactPlane {
    /// Point on the rigid contact plane in millimeters.
    pub origin_mm: [f64; 3],
    /// Outward normal pointing from the rigid wall into the admissible half-space.
    pub normal: [f64; 3],
    /// Normal penalty stiffness per active node in `N/mm` (`> 0`).
    pub penalty_stiffness_n_per_mm: f64,
}

impl ContactPlane {
    /// Validates parameters and returns the normalized plane normal vector.
    pub fn validate_and_unit_normal(&self) -> Result<[f64; 3], SimError> {
        for &c in &self.origin_mm {
            if !c.is_finite() {
                return Err(SimError::InvalidParameter(format!(
                    "ContactPlane origin_mm contains non-finite value {c}"
                )));
            }
        }
        for &c in &self.normal {
            if !c.is_finite() {
                return Err(SimError::InvalidParameter(format!(
                    "ContactPlane normal contains non-finite value {c}"
                )));
            }
        }
        let n_len = norm3(self.normal);
        if !n_len.is_finite() || n_len <= 1e-12 {
            return Err(SimError::InvalidParameter(
                "ContactPlane normal must have non-zero length".to_string(),
            ));
        }
        if !self.penalty_stiffness_n_per_mm.is_finite() || self.penalty_stiffness_n_per_mm <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "ContactPlane penalty_stiffness_n_per_mm must be finite and > 0, got {}",
                self.penalty_stiffness_n_per_mm
            )));
        }
        Ok(scale3(self.normal, n_len.recip()))
    }
}

/// Final results of a frictionless penalty contact FEA solve against rigid [`ContactPlane`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactResult {
    /// Final nodal displacements `[ux, uy, uz]` in millimeters.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Representative element von Mises stress in MPa.
    pub von_mises_mpa: Vec<f64>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Sorted indices of mesh nodes in active contact (`g < 0`) at convergence.
    pub active_contact_nodes: Vec<usize>,
    /// Maximum normal interpenetration depth `max(-g_i, 0)` in millimeters.
    pub max_penetration_mm: f64,
    /// Sum of normal contact reaction forces `sum(k_p * (-g_i))` across all active contacts in N.
    pub total_contact_reaction_n: f64,
    /// Final free-DOF equilibrium residual Euclidean norm `||f_ext - K u - f_contact||_2`.
    pub equilibrium_residual: f64,
    /// Number of active-set Newton-Raphson iterations executed.
    pub iterations: usize,
    /// `true` when active set and equilibrium residual converged within `max_newton_iterations`.
    pub converged: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct GaussPlasticState {
    eps_p: [f64; 6],
    alpha: f64,
}

/// Exact J2 von Mises radial return-mapping stress update with consistent elastoplastic tangent `C_ep`.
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

    let mut c_ep = [[0.0_f64; 6]; 6];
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
            c_ep[r][c] = vol + two_g_theta * i_dev - two_g_theta_bar * n_hat[r] * n_hat[c];
        }
    }

    (
        sig_new,
        c_ep,
        GaussPlasticState {
            eps_p: eps_p_new,
            alpha: alpha_new,
        },
    )
}

/// Solves 3D J2 von Mises elastoplastic FEA on a `Tet4`/`Tet10` mesh using incremental
/// load stepping, radial-return stress integration, and Newton-Raphson equilibrium iterations
/// with the consistent elastoplastic tangent modulus `C_ep`.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_elastoplastic<R>(
    mesh: &TetMesh,
    material: &PlasticMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: &NonlinearSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<ElastoPlasticResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    material.validate()?;
    config.validate()?;
    check_boundary_conditions(mesh.nodes.len(), bcs)?;

    let d_elastic = material.elastic.elasticity_matrix()?;
    let e_mpa = material.elastic.youngs_modulus_mpa;
    let nu = material.elastic.poisson_ratio;
    let sigma_y = material.yield_stress_mpa;
    let h_mod = material.hardening_modulus_mpa;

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

    let mut committed = vec![GaussPlasticState::default(); n_elem * gp_per_elem];
    let mut trial = committed.clone();
    let mut full_u = vec![0.0_f64; n_dof];
    let mut elem_vm = vec![0.0_f64; n_elem];
    let mut elem_alpha = vec![0.0_f64; n_elem];

    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];
    let mut b_buf = vec![0.0_f64; 6 * max_edof];
    let mut ke_buf = vec![0.0_f64; max_edof * max_edof];

    let mut global_to_free = vec![None; n_dof];
    for (f_idx, &g_dof) in free.iter().enumerate() {
        global_to_free[g_dof] = Some(f_idx);
    }

    let mut load_step_residuals = Vec::with_capacity(config.load_steps);
    let mut all_converged = true;

    for step in 1..=config.load_steps {
        let lambda = (step as f64) / (config.load_steps as f64);
        for (&g, &val) in cons.iter().zip(u_c_full.iter()) {
            full_u[g] = lambda * val;
        }
        let f_target: Vec<f64> = f_ext_full.iter().map(|&f| lambda * f).collect();
        let f_free_norm = free
            .iter()
            .map(|&g| f_target[g] * f_target[g])
            .sum::<f64>()
            .sqrt();
        let res_scale = f_free_norm.max(1.0);

        let mut step_converged = false;
        let mut final_res = 0.0_f64;

        for _ in 0..config.max_newton_iterations {
            let mut k_builder = CsrBuilder::new(n_dof, n_dof);
            let mut f_int = vec![0.0_f64; n_dof];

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
                        let (sig, c_ep, st_new) = j2_radial_return(
                            eps,
                            committed[ei],
                            &d_elastic,
                            e_mpa,
                            nu,
                            sigma_y,
                            h_mod,
                        );
                        trial[ei] = st_new;
                        elem_vm[ei] = von_mises_stress(sig);
                        elem_alpha[ei] = st_new.alpha;
                        add_bt_d_b(b_slice, &c_ep, vol, edof, ke_slice);
                        accumulate_internal_force(b_slice, &sig, vol, elem, &mut f_int);
                    }
                    ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                        let mut coords = [[0.0_f64; 3]; 10];
                        for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                            *slot = mesh.nodes[ni];
                        }
                        let mut max_vm = 0.0_f64;
                        let mut max_al = 0.0_f64;
                        for (gp, (l, w_ref)) in tet_gauss4().iter().enumerate() {
                            let (det_j, _, grads) = tet10_eval_jacobian(&coords, *l);
                            let dv = det_j * w_ref;
                            b_matrix_at_grads(&grads, b_slice);
                            let eps = strain_from_b(b_slice, &u_e[..edof], edof);
                            let idx = ei * 4 + gp;
                            let (sig, c_ep, st_new) = j2_radial_return(
                                eps,
                                committed[idx],
                                &d_elastic,
                                e_mpa,
                                nu,
                                sigma_y,
                                h_mod,
                            );
                            trial[idx] = st_new;
                            max_vm = max_vm.max(von_mises_stress(sig));
                            max_al = max_al.max(st_new.alpha);
                            add_bt_d_b(b_slice, &c_ep, dv, edof, ke_slice);
                            accumulate_internal_force(b_slice, &sig, dv, elem, &mut f_int);
                        }
                        elem_vm[ei] = max_vm;
                        elem_alpha[ei] = max_al;
                    }
                }

                for r in 0..edof {
                    for c in (r + 1)..edof {
                        ke_slice[c * edof + r] = ke_slice[r * edof + c];
                    }
                }
                for (a, &na) in elem.iter().enumerate() {
                    for (b_i, &nb) in elem.iter().enumerate() {
                        for da in 0..3 {
                            let row = 3 * na + da;
                            let lr = 3 * a + da;
                            for db in 0..3 {
                                let col = 3 * nb + db;
                                let lc = 3 * b_i + db;
                                k_builder.add(row, col, ke_slice[lr * edof + lc]);
                            }
                        }
                    }
                }
            }

            let rhs_f: Vec<f64> = free.iter().map(|&g| f_target[g] - f_int[g]).collect();
            final_res = rhs_f.iter().map(|v| v * v).sum::<f64>().sqrt();
            if final_res <= config.tolerance * res_scale {
                step_converged = true;
                break;
            }

            let k_t = k_builder.build();
            let k_ff = k_t.extract_principal_submatrix(&free, &global_to_free);
            let linear_tol = (config.tolerance * 1e-2).clamp(1e-12, 1e-6);
            let linear_max_iter = (free.len() * 4).clamp(2_000, 12_000);
            let du_f = solve_spd_csr_with_preconditioner::<R>(
                client,
                &k_ff,
                &rhs_f,
                config.preconditioner.to_numr(),
                linear_tol,
                linear_max_iter,
                dtype,
            )?;
            check_finite_slice(&du_f, "elastoplastic Newton-Raphson increment")?;
            for (&g, &du) in free.iter().zip(du_f.iter()) {
                full_u[g] += du;
            }
        }

        if !step_converged {
            all_converged = false;
        }
        committed.copy_from_slice(&trial);
        load_step_residuals.push(final_res);
    }

    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }
    let max_von_mises_mpa = elem_vm.iter().copied().fold(0.0_f64, f64::max);
    let max_equivalent_plastic_strain = elem_alpha.iter().copied().fold(0.0_f64, f64::max);

    Ok(ElastoPlasticResult {
        displacements_mm,
        von_mises_mpa: elem_vm,
        equivalent_plastic_strain: elem_alpha,
        max_equivalent_plastic_strain,
        max_von_mises_mpa,
        max_displacement_mm,
        load_step_residuals,
        converged: all_converged,
    })
}

/// Solves frictionless penalty contact between an elastic `Tet4`/`Tet10` body and one or more
/// rigid [`ContactPlane`]s using active-set Newton-Raphson enforcement.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_contact<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    contact_planes: &[ContactPlane],
    config: &NonlinearSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<ContactResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    config.validate()?;
    let d_mat = material.elasticity_matrix()?;

    if contact_planes.is_empty() {
        return Err(SimError::InvalidParameter(
            "solve_tet_contact requires at least one ContactPlane".to_string(),
        ));
    }

    let mut prepared_planes = Vec::with_capacity(contact_planes.len());
    for plane in contact_planes {
        let unit_n = plane.validate_and_unit_normal()?;
        prepared_planes.push((plane.origin_mm, unit_n, plane.penalty_stiffness_n_per_mm));
    }

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_elastic = assemble_tet_stiffness_csr(mesh, material)?;
    let f_ext = assemble_structural_loads(mesh, loads, tractions)?;

    let (fixed_mask, prescribed) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free, cons, u_c) = partition_structural_dofs(&fixed_mask, &prescribed);

    let mut global_to_free = vec![None; n_dof];
    for (f_idx, &g_dof) in free.iter().enumerate() {
        global_to_free[g_dof] = Some(f_idx);
    }

    let mut full_u = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u[g] = val;
    }

    let f_free_norm = free
        .iter()
        .map(|&g| f_ext[g] * f_ext[g])
        .sum::<f64>()
        .sqrt();
    let res_scale = f_free_norm.max(1.0);

    let mut prev_active: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut converged = false;
    let mut iterations = 0usize;
    let mut ku = vec![0.0_f64; n_dof];

    for iter in 0..config.max_newton_iterations {
        iterations = iter + 1;
        // Include touching nodes (g <= 1e-12) on the initial trial solve so bodies resting
        // directly on a contact plane without separate normal Dirichlet BCs are non-singular.
        let gap_threshold = if iter == 0 { 1e-12 } else { 0.0 };

        let mut active: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut f_contact = vec![0.0_f64; n_dof];
        let mut k_builder = CsrBuilder::new(n_dof, n_dof);

        // Copy elastic stiffness entries into the tangent builder.
        for row in 0..n_dof {
            let start = k_elastic.row_ptr[row];
            let end = k_elastic.row_ptr[row + 1];
            for idx in start..end {
                k_builder.add(row, k_elastic.col_idx[idx], k_elastic.values[idx]);
            }
        }

        for ni in 0..n_nodes {
            if fixed_mask[ni][0] && fixed_mask[ni][1] && fixed_mask[ni][2] {
                continue;
            }
            let x_curr = [
                mesh.nodes[ni][0] + full_u[3 * ni],
                mesh.nodes[ni][1] + full_u[3 * ni + 1],
                mesh.nodes[ni][2] + full_u[3 * ni + 2],
            ];
            for (pi, &(origin, normal, k_p)) in prepared_planes.iter().enumerate() {
                let gap = dot3(sub3(x_curr, origin), normal);
                if gap < gap_threshold {
                    active.insert((ni, pi));
                    for d in 0..3 {
                        f_contact[3 * ni + d] += k_p * gap * normal[d];
                    }
                    for r in 0..3 {
                        for c in 0..3 {
                            k_builder.add(3 * ni + r, 3 * ni + c, k_p * normal[r] * normal[c]);
                        }
                    }
                }
            }
        }

        k_elastic.matvec(&full_u, &mut ku)?;
        let rhs_f: Vec<f64> = free
            .iter()
            .map(|&g| f_ext[g] - (ku[g] + f_contact[g]))
            .collect();
        let iter_res = rhs_f.iter().map(|v| v * v).sum::<f64>().sqrt();

        if iter > 0 && active == prev_active && iter_res <= config.tolerance * res_scale {
            converged = true;
            break;
        }
        prev_active = active;

        let k_t = k_builder.build();
        let k_ff = k_t.extract_principal_submatrix(&free, &global_to_free);
        let linear_tol = (config.tolerance * 1e-2).clamp(1e-12, 1e-6);
        let linear_max_iter = (free.len() * 4).clamp(2_000, 12_000);
        let du_f = solve_spd_csr_with_preconditioner::<R>(
            client,
            &k_ff,
            &rhs_f,
            config.preconditioner.to_numr(),
            linear_tol,
            linear_max_iter,
            dtype,
        )?;
        check_finite_slice(&du_f, "contact Newton-Raphson increment")?;
        for (&g, &du) in free.iter().zip(du_f.iter()) {
            full_u[g] += du;
        }
    }

    // Recompute final contact diagnostics and equilibrium residual at the converged state.
    let mut active_nodes_set = BTreeSet::new();
    let mut max_penetration_mm = 0.0_f64;
    let mut total_contact_reaction_n = 0.0_f64;
    let mut f_contact_final = vec![0.0_f64; n_dof];

    for ni in 0..n_nodes {
        if fixed_mask[ni][0] && fixed_mask[ni][1] && fixed_mask[ni][2] {
            continue;
        }
        let x_curr = [
            mesh.nodes[ni][0] + full_u[3 * ni],
            mesh.nodes[ni][1] + full_u[3 * ni + 1],
            mesh.nodes[ni][2] + full_u[3 * ni + 2],
        ];
        for &(origin, normal, k_p) in &prepared_planes {
            let gap = dot3(sub3(x_curr, origin), normal);
            if gap < 0.0 {
                let pen = -gap;
                active_nodes_set.insert(ni);
                max_penetration_mm = max_penetration_mm.max(pen);
                total_contact_reaction_n += k_p * pen;
                for d in 0..3 {
                    f_contact_final[3 * ni + d] += k_p * gap * normal[d];
                }
            }
        }
    }

    k_elastic.matvec(&full_u, &mut ku)?;
    let final_res = free
        .iter()
        .map(|&g| {
            let r = f_ext[g] - (ku[g] + f_contact_final[g]);
            r * r
        })
        .sum::<f64>()
        .sqrt();

    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }

    let (von_mises_mpa, _) = recover_tet_stresses(mesh, &d_mat, &full_u)?;
    let max_von_mises_mpa = von_mises_mpa.iter().copied().fold(0.0_f64, f64::max);

    Ok(ContactResult {
        displacements_mm,
        von_mises_mpa,
        max_displacement_mm,
        max_von_mises_mpa,
        active_contact_nodes: active_nodes_set.into_iter().collect(),
        max_penetration_mm,
        total_contact_reaction_n,
        equilibrium_residual: final_res,
        iterations,
        converged,
    })
}

fn strain_from_b(b: &[f64], u_e: &[f64], edof: usize) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (r, slot) in eps.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for c in 0..edof {
            s += b[off + c] * u_e[c];
        }
        *slot = s;
    }
    eps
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{
        ContactPlane, NonlinearSolverConfig, PlasticMaterial, solve_tet_contact,
        solve_tet_elastoplastic,
    };
    use crate::fea::{DirichletBc, IsotropicMaterial, SurfaceTraction};
    use crate::mesher::{ElementOrder, TetMesh, generate_tet_mesh_from_box};

    fn boundary_tris_at_z(mesh: &TetMesh, z_target: f64) -> Vec<[usize; 3]> {
        mesh.boundary_triangles()
            .into_iter()
            .filter(|&[i0, i1, i2]| {
                (mesh.nodes[i0][2] - z_target).abs() < 1e-6
                    && (mesh.nodes[i1][2] - z_target).abs() < 1e-6
                    && (mesh.nodes[i2][2] - z_target).abs() < 1e-6
            })
            .collect()
    }

    #[test]
    fn elastoplastic_uniaxial_bar_matches_analytical_plastic_strain()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // Uniaxial bar: 10 x 10 x 20 mm, loaded uniformly on z = 20 mm.
        let w = 10.0;
        let l = 20.0;
        let mesh =
            generate_tet_mesh_from_box([0.0, 0.0, 0.0], [w, w, l], 2, 2, 4, ElementOrder::Tet4)?;

        let e_mpa = 200_000.0;
        let sigma_y = 250.0;
        let h_mod = 25_000.0;
        let plastic_mat = PlasticMaterial {
            elastic: IsotropicMaterial {
                youngs_modulus_mpa: e_mpa,
                poisson_ratio: 0.3,
                density_kg_m3: 7850.0,
                thermal_conductivity_w_mk: 50.0,
            },
            yield_stress_mpa: sigma_y,
            hardening_modulus_mpa: h_mod,
        };

        // Statically determinate uniaxial support: z = 0 fixed in Z, x = 0 fixed in X, y = 0 fixed in Y.
        let z0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[2].abs() < 1e-6).then_some(i))
            .collect();
        let x0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let y0: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[1].abs() < 1e-6).then_some(i))
            .collect();

        let bcs = vec![
            DirichletBc {
                nodes: z0,
                fix_xyz: [false, false, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: x0,
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: y0,
                fix_xyz: [false, true, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
        ];

        let top_tris = boundary_tris_at_z(&mesh, l);
        let top_nodes: Vec<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| ((p[2] - l).abs() < 1e-6).then_some(i))
            .collect();
        let cfg = NonlinearSolverConfig {
            load_steps: 8,
            max_newton_iterations: 20,
            tolerance: 1e-9,
            ..NonlinearSolverConfig::default()
        };

        // 1. Below yield: exact linear-elastic response with eps_p == 0.0.
        let sigma_elastic = 150.0;
        let elastic_res = solve_tet_elastoplastic::<CpuRuntime>(
            &mesh,
            &plastic_mat,
            &bcs,
            &[],
            &[SurfaceTraction {
                triangles: top_tris.clone(),
                traction_mpa: [0.0, 0.0, sigma_elastic],
            }],
            &cfg,
            &client,
            DType::F64,
        )?;
        assert!(elastic_res.converged);
        assert_eq!(elastic_res.max_equivalent_plastic_strain, 0.0);
        let avg_uz_el: f64 = top_nodes
            .iter()
            .map(|&n| elastic_res.displacements_mm[n][2])
            .sum::<f64>()
            / (top_nodes.len() as f64);
        let expected_uz_el = (sigma_elastic / e_mpa) * l;
        assert!(
            ((avg_uz_el - expected_uz_el) / expected_uz_el).abs() < 1e-6,
            "below-yield uz {avg_uz_el} should match analytical {expected_uz_el}"
        );

        // 2. Past yield: exact analytical plastic strain eps_p = (sigma - sigma_y) / H.
        let sigma_plastic = 350.0;
        let plastic_res = solve_tet_elastoplastic::<CpuRuntime>(
            &mesh,
            &plastic_mat,
            &bcs,
            &[],
            &[SurfaceTraction {
                triangles: top_tris,
                traction_mpa: [0.0, 0.0, sigma_plastic],
            }],
            &cfg,
            &client,
            DType::F64,
        )?;
        assert!(plastic_res.converged);
        assert_eq!(plastic_res.load_step_residuals.len(), cfg.load_steps);

        let expected_eps_p = (sigma_plastic - sigma_y) / h_mod;
        let rel_err_eps_p =
            ((plastic_res.max_equivalent_plastic_strain - expected_eps_p) / expected_eps_p).abs();
        assert!(
            rel_err_eps_p < 0.01,
            "plastic strain {} differed from analytical {} by {:.3}%",
            plastic_res.max_equivalent_plastic_strain,
            expected_eps_p,
            rel_err_eps_p * 100.0
        );

        let avg_uz_pl: f64 = top_nodes
            .iter()
            .map(|&n| plastic_res.displacements_mm[n][2])
            .sum::<f64>()
            / (top_nodes.len() as f64);
        let expected_uz_pl = (sigma_plastic / e_mpa + expected_eps_p) * l;
        assert!(
            ((avg_uz_pl - expected_uz_pl) / expected_uz_pl).abs() < 0.01,
            "post-yield uz {avg_uz_pl} differed from analytical {expected_uz_pl}"
        );
        Ok(())
    }

    #[test]
    fn contact_elastic_block_matches_reaction_and_penetration()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // 10 x 10 x 10 mm elastic block resting on rigid plane z = 0, pushed downward with F = 1000 N.
        let size = 10.0;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [size, size, size],
            2,
            2,
            2,
            ElementOrder::Tet4,
        )?;
        let mat = IsotropicMaterial {
            youngs_modulus_mpa: 200_000.0,
            poisson_ratio: 0.0,
            density_kg_m3: 7850.0,
            thermal_conductivity_w_mk: 50.0,
        };

        // Restrain lateral X/Y rigid-body motion on all nodes; leave Z completely free so
        // the rigid ContactPlane carries 100% of the vertical load.
        let all_nodes: BTreeSet<usize> = (0..mesh.nodes.len()).collect();
        let bcs = vec![DirichletBc {
            nodes: all_nodes,
            fix_xyz: [true, true, false],
            prescribed_mm: [0.0, 0.0, 0.0],
        }];

        let top_tris = boundary_tris_at_z(&mesh, size);
        let applied_pressure_mpa = 10.0;
        let applied_force_n = applied_pressure_mpa * size * size; // 1000 N
        let k_penalty = 1.0e5; // N/mm per contact node

        let plane = ContactPlane {
            origin_mm: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            penalty_stiffness_n_per_mm: k_penalty,
        };
        let cfg = NonlinearSolverConfig {
            load_steps: 1,
            max_newton_iterations: 20,
            tolerance: 1e-10,
            ..NonlinearSolverConfig::default()
        };

        let res = solve_tet_contact::<CpuRuntime>(
            &mesh,
            &mat,
            &bcs,
            &[],
            &[SurfaceTraction {
                triangles: top_tris,
                traction_mpa: [0.0, 0.0, -applied_pressure_mpa],
            }],
            &[plane],
            &cfg,
            &client,
            DType::F64,
        )?;

        assert!(res.converged);
        assert!(res.equilibrium_residual < 1e-6);
        assert!(!res.active_contact_nodes.is_empty());

        let reaction_rel_err =
            ((res.total_contact_reaction_n - applied_force_n) / applied_force_n).abs();
        assert!(
            reaction_rel_err < 1e-3,
            "contact reaction {} N differed from applied load {} N (rel_err={reaction_rel_err:.3e})",
            res.total_contact_reaction_n,
            applied_force_n
        );

        // Sum of nodal penetrations equals F / k_penalty exactly for parallel penalty springs.
        let sum_penetration: f64 = res
            .active_contact_nodes
            .iter()
            .map(|&ni| (-res.displacements_mm[ni][2]).max(0.0))
            .sum();
        let expected_sum_pen = applied_force_n / k_penalty;
        let pen_rel_err = ((sum_penetration - expected_sum_pen) / expected_sum_pen).abs();
        assert!(
            pen_rel_err < 1e-3,
            "sum penetration {sum_penetration} mm differed from F / k_penalty = {expected_sum_pen} mm (rel_err={pen_rel_err:.3e})"
        );
        Ok(())
    }
}
