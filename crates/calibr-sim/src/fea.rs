//! Body-fitted Tet4/Tet10 structural, modal, thermal, buckling, SIMP topology, and `femr` Hex8 FEA solvers.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use femr::core::{
    DofMask, Element as FemrElement, ElementId as FemrElementId, ElementKind, LoadCase, LoadCaseId,
    Material as FemrMaterial, MaterialId as FemrMaterialId, MaterialKind,
    NodalLoad as FemrNodalLoad, Node as FemrNode, NodeId as FemrNodeId, StructuralModel,
};
use femr::solver::{MassFormulation, SolverConfig, solve_static, solve_static_with_prescribed};
use numr::algorithm::iterative::{
    CgOptions, IterativeSolvers, PreconditionerType, SparseEigOptions, WhichEigenvalues,
};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, CsrMatrix, DIRECT_SOLVE_MAX_DOF, SimError, check_finite_slice, check_float_dtype,
    cross3, dot3, invert_jac_3x3_t, norm3, scale3, solve_spd_csr_numr,
    solve_spd_csr_with_preconditioner, sub3, tensor_from_f64, tensor_to_f64,
};
use crate::mesher::{
    ElementOrder, TetMesh, sorted_edge_key, tet_det4, tet_gauss4, tet10_eval_jacobian,
};

const MM_TO_M: f64 = 1e-3;
const M_TO_MM: f64 = 1e3;
const MPA_TO_PA: f64 = 1e6;
const KG_M3_TO_TONNE_MM3: f64 = 1e-12;
const W_MK_TO_W_MMK: f64 = 1e-3;
const W_M2_TO_W_MM2: f64 = 1e-6;

/// Linear elastic isotropic material properties in engineering CAD units (`MPa`, `kg/m^3`, `W/(m*K)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotropicMaterial {
    /// Young's modulus `E` in MPa (`N/mm^2`, `> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio `nu` in `(-1, 0.5)`.
    pub poisson_ratio: f64,
    /// Mass density in `kg/m^3` (`>= 0`).
    pub density_kg_m3: f64,
    /// Thermal conductivity `k` in `W/(m*K)` (`> 0` for thermal studies).
    pub thermal_conductivity_w_mk: f64,
}

impl IsotropicMaterial {
    /// Structural steel preset (`E = 210 GPa`, `nu = 0.3`, `rho = 7850 kg/m^3`, `k = 50 W/(m*K)`).
    #[must_use]
    pub const fn steel() -> Self {
        Self {
            youngs_modulus_mpa: 210_000.0,
            poisson_ratio: 0.3,
            density_kg_m3: 7850.0,
            thermal_conductivity_w_mk: 50.0,
        }
    }

    /// Validates elastic and physical bounds for structural analysis.
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.youngs_modulus_mpa.is_finite() || self.youngs_modulus_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "youngs_modulus_mpa must be finite and > 0, got {}",
                self.youngs_modulus_mpa
            )));
        }
        if !self.poisson_ratio.is_finite()
            || self.poisson_ratio <= -1.0
            || self.poisson_ratio >= 0.5
        {
            return Err(SimError::InvalidParameter(format!(
                "poisson_ratio must lie in (-1, 0.5), got {}",
                self.poisson_ratio
            )));
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "density_kg_m3 must be finite and >= 0, got {}",
                self.density_kg_m3
            )));
        }
        if !self.thermal_conductivity_w_mk.is_finite() || self.thermal_conductivity_w_mk < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "thermal_conductivity_w_mk must be finite and >= 0, got {}",
                self.thermal_conductivity_w_mk
            )));
        }
        Ok(())
    }

    /// Computes the symmetric 6x6 3D isotropic linear-elastic constitutive matrix `D` in MPa
    /// using Voigt strain ordering `[exx, eyy, ezz, gam_xy, gam_yz, gam_xz]`.
    pub(crate) fn elasticity_matrix(&self) -> Result<[[f64; 6]; 6], SimError> {
        self.validate()?;
        let e = self.youngs_modulus_mpa;
        let nu = self.poisson_ratio;
        let fac = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let c11 = fac * (1.0 - nu);
        let c12 = fac * nu;
        let c44 = fac * 0.5 * (1.0 - 2.0 * nu);
        Ok([
            [c11, c12, c12, 0.0, 0.0, 0.0],
            [c12, c11, c12, 0.0, 0.0, 0.0],
            [c12, c12, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c44, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c44],
        ])
    }
}

/// Essential displacement boundary condition applied to a set of mesh node indices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirichletBc {
    /// Mesh node indices restrained by this boundary condition.
    pub nodes: BTreeSet<usize>,
    /// Degrees of freedom restrained along `[X, Y, Z]`.
    pub fix_xyz: [bool; 3],
    /// Prescribed displacements `[ux, uy, uz]` in millimeters for fixed axes.
    pub prescribed_mm: [f64; 3],
}

/// Concentrated nodal force in Newtons applied to a single mesh node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalLoad {
    /// Target mesh node index.
    pub node: usize,
    /// Global force components `[Fx, Fy, Fz]` in Newtons.
    pub force_n: [f64; 3],
}

/// Uniform surface traction vector in MPa (`N/mm^2`) integrated over boundary corner triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTraction {
    /// Corner triangles `[n0, n1, n2]` on the loaded surface (`Tet10` midsides resolved automatically).
    pub triangles: Vec<[usize; 3]>,
    /// Traction vector `[tx, ty, tz]` in MPa (`N/mm^2`).
    pub traction_mpa: [f64; 3],
}

/// Essential prescribed temperature boundary condition in degrees Celsius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedTemperatureBc {
    /// Mesh node indices held at `temperature_c`.
    pub nodes: BTreeSet<usize>,
    /// Prescribed nodal temperature in degrees Celsius.
    pub temperature_c: f64,
}

/// Uniform normal surface heat flux in `W/m^2` integrated over boundary triangles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceHeatFlux {
    /// Corner triangles `[n0, n1, n2]` receiving heat flux.
    pub triangles: Vec<[usize; 3]>,
    /// Heat flux into the solid in `W/m^2`.
    pub flux_w_m2: f64,
}

/// Preconditioner strategy for sparse conjugate-gradient static FEA solves.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SparsePreconditioner {
    /// Diagonal Jacobi inverse scaling (`M^-1 = diag(A)^-1`).
    #[default]
    Jacobi,
    /// Polynomial Chebyshev preconditioner using Gershgorin spectral bounds.
    Chebyshev,
    /// Algebraic multigrid (AMG) preconditioner.
    Amg,
}

impl SparsePreconditioner {
    pub(crate) const fn to_numr(self) -> PreconditionerType {
        match self {
            Self::Jacobi => PreconditionerType::Jacobi,
            Self::Chebyshev => PreconditionerType::Chebyshev,
            Self::Amg => PreconditionerType::Amg,
        }
    }
}

/// Configuration for [`solve_tet_static_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticSolverConfig {
    /// Sparse preconditioner passed to `numr` conjugate gradient.
    pub preconditioner: SparsePreconditioner,
    /// Relative residual convergence tolerance (`> 0`).
    pub tolerance: f64,
    /// Maximum conjugate gradient iterations (`>= 1`).
    pub max_iterations: usize,
}

impl Default for StaticSolverConfig {
    fn default() -> Self {
        Self {
            preconditioner: SparsePreconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 4_000,
        }
    }
}

/// Linear static structural FEA results in millimeters and megapascals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticFeaResult {
    /// Nodal displacements `[ux, uy, uz]` in millimeters for every node.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Representative Von Mises equivalent stress per element in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Extrapolated and averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in MPa.
    pub nodal_stress_mpa: Vec<[f64; 6]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element Von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Global free-DOF equilibrium residual Euclidean norm `||K_ff u_f - rhs||_2`.
    pub equilibrium_residual: f64,
}

/// Undamped natural vibration modal results sorted ascending by frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalFeaResult {
    /// Natural vibration frequencies `f_i = omega_i / (2 pi)` in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Mass-normalized 3D mode shape displacement vectors per mode.
    pub mode_shapes: Vec<Vec<[f64; 3]>>,
}

/// Steady-state thermal conduction temperature field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalFeaResult {
    /// Nodal temperatures in degrees Celsius.
    pub temperatures_c: Vec<f64>,
    /// Minimum temperature across all mesh nodes in degrees Celsius.
    pub min_temp_c: f64,
    /// Maximum temperature across all mesh nodes in degrees Celsius.
    pub max_temp_c: f64,
}

/// Linearized eigenvalue buckling critical load multipliers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucklingFeaResult {
    /// Lowest positive critical buckling load multipliers `lambda_i` sorted ascending.
    pub critical_load_factors: Vec<f64>,
}

/// Configuration for density-based SIMP topology optimization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimpConfig {
    /// Target material volume fraction in `(0.0, 1.0]`.
    pub volume_fraction: f64,
    /// Penalization exponent `p >= 1.0` (typically `3.0`).
    pub penalty: f64,
    /// Mesh-independent sensitivity filter radius in millimeters (`>= 0.0`).
    pub filter_radius_mm: f64,
    /// Maximum optimality-criteria update iterations.
    pub max_iterations: usize,
    /// Maximum element density change convergence tolerance (`> 0.0`).
    pub tol: f64,
}

/// Outputs of density-based SIMP compliance minimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimpResult {
    /// Final per-element relative densities in `(0, 1]`.
    pub densities: Vec<f64>,
    /// Initial structural compliance `u^T K u` in `N*mm` at iteration `0`.
    pub initial_compliance: f64,
    /// Final structural compliance `u^T K u` in `N*mm`.
    pub final_compliance: f64,
    /// Number of SIMP optimization iterations executed.
    pub iterations: usize,
}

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
fn check_geometric_rigid_body_modes(mesh: &TetMesh, bcs: &[DirichletBc]) -> Result<(), SimError> {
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

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh using `numr::Runtime`.
pub fn solve_tet_static<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_tet_static_impl::<R>(mesh, material, bcs, loads, tractions, None, client, dtype)
}

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh using `numr` preconditioned
/// conjugate gradient configured by [`StaticSolverConfig`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_static_with_config<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "StaticSolverConfig tolerance must be finite and > 0, got {}",
            config.tolerance
        )));
    }
    if config.max_iterations == 0 {
        return Err(SimError::InvalidParameter(
            "StaticSolverConfig max_iterations must be >= 1".to_string(),
        ));
    }
    solve_tet_static_impl::<R>(
        mesh,
        material,
        bcs,
        loads,
        tractions,
        Some(*config),
        client,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_tet_static_impl<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: Option<StaticSolverConfig>,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    check_geometric_rigid_body_modes(mesh, bcs)?;
    let d_mat = material.elasticity_matrix()?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_tet_stiffness(mesh, &d_mat, None)?;
    let f_global = assemble_structural_loads(mesh, loads, tractions)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_vals);

    let (full_u, equilibrium_residual) = match config {
        Some(cfg) => solve_partitioned_static_with_config::<R>(
            client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, &cfg, dtype,
        )?,
        None => solve_partitioned_static::<R>(
            client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
        )?,
    };

    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }

    let (element_von_mises_mpa, nodal_stress_mpa) = recover_tet_stresses(mesh, &d_mat, &full_u)?;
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
        equilibrium_residual,
    })
}

/// Solves undamped structural natural frequencies and mass-normalized mode shapes via
/// dense Cholesky reduction (for `n_dof <= DIRECT_SOLVE_MAX_DOF`) or device-resident
/// shift-invert sparse generalized Lanczos (`numr::IterativeSolvers::sparse_eig_generalized_symmetric`).
pub fn solve_tet_modal<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    num_modes: usize,
    client: &R::Client,
    dtype: DType,
) -> Result<ModalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if num_modes == 0 {
        return Err(SimError::InvalidParameter(
            "num_modes must be >= 1".to_string(),
        ));
    }
    validate_mesh_for_fea(mesh)?;
    check_geometric_rigid_body_modes(mesh, bcs)?;
    let d_mat = material.elasticity_matrix()?;
    if material.density_kg_m3 <= 0.0 {
        return Err(SimError::InvalidParameter(
            "modal analysis requires positive material density_kg_m3".to_string(),
        ));
    }

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_tet_stiffness(mesh, &d_mat, None)?;
    let rho_tonne_mm3 = material.density_kg_m3 * KG_M3_TO_TONNE_MM3;
    let m_global = assemble_tet_consistent_mass(mesh, rho_tonne_mm3)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, _, _) = partition_structural_dofs(&fixed_mask, &prescribed_vals);
    let nf = free_dofs.len();
    if nf == 0 {
        return Err(SimError::Solver(
            "modal model has zero free degrees of freedom".to_string(),
        ));
    }

    let global_to_free = build_global_to_free_map(n_dof, &free_dofs);
    let k_ff_csr = k_global.extract_principal_submatrix(&free_dofs, &global_to_free);
    let m_ff_csr = m_global.extract_principal_submatrix(&free_dofs, &global_to_free);

    let k_scale = k_ff_csr
        .diagonal()
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    let m_scale = m_ff_csr
        .diagonal()
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if k_scale <= 0.0 || m_scale <= 0.0 {
        return Err(SimError::Solver(
            "zero diagonal scale in modal matrices".to_string(),
        ));
    }

    let device = client.device();
    let (eig_vals, phi_data, n_cols) = if nf <= DIRECT_SOLVE_MAX_DOF {
        let k_ff = k_ff_csr.to_dense();
        let m_ff = m_ff_csr.to_dense();
        let k_t = tensor_from_f64::<R>(&k_ff, &[nf, nf], dtype, device)?;
        let m_t = tensor_from_f64::<R>(&m_ff, &[nf, nf], dtype, device)?;
        let k_hat = client.div_scalar(&k_t.contiguous()?, k_scale)?;
        let m_hat = client.div_scalar(&m_t.contiguous()?, m_scale)?;

        let (l, a_sym) = cholesky_reduce_symmetric::<R>(client, &m_hat, &k_hat)?;

        let eig = client.eig_decompose_symmetric(&a_sym.contiguous()?)?;
        let u_upper = l.t()?.contiguous()?;
        let phi_t = client.solve_triangular_upper(&u_upper, &eig.eigenvectors.contiguous()?)?;

        (tensor_to_f64(&eig.eigenvalues)?, tensor_to_f64(&phi_t)?, nf)
    } else {
        let k_req = num_modes.min(nf);
        let k_hat_csr = k_ff_csr
            .scaled(k_scale.recip())
            .to_numr_csr::<R>(dtype, device)?;
        let m_hat_csr = m_ff_csr
            .scaled(m_scale.recip())
            .to_numr_csr::<R>(dtype, device)?;
        let opts = SparseEigOptions {
            max_iter: 200,
            tol: if dtype == DType::F64 { 1e-10 } else { 1e-5 },
            which: WhichEigenvalues::SmallestReal,
            ncv: Some((2 * k_req + 8).min(nf)),
        };
        let eig =
            client.sparse_eig_generalized_symmetric(&k_hat_csr, &m_hat_csr, k_req, 0.0, opts)?;
        let vals = tensor_to_f64(&eig.eigenvalues)?;
        let vecs = tensor_to_f64(&eig.eigenvectors)?;
        let cols = vals.len();
        (vals, vecs, cols)
    };
    check_finite_slice(&eig_vals, "modal eigenvalues")?;
    check_finite_slice(&phi_data, "modal eigenvectors")?;

    let ratio = k_scale / m_scale;
    let mut pairs: Vec<(usize, f64)> = eig_vals
        .iter()
        .enumerate()
        .filter_map(|(col, &v)| {
            let lambda = v * ratio;
            (lambda.is_finite() && lambda > 0.0).then_some((col, lambda))
        })
        .collect();

    if pairs.is_empty() {
        return Err(SimError::Solver(
            "modal analysis found no positive eigenvalues".to_string(),
        ));
    }
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1));

    let keep = pairs.len().min(num_modes);
    let mut frequencies_hz = Vec::with_capacity(keep);
    let mut mode_shapes = Vec::with_capacity(keep);

    let mut m_phi = vec![0.0_f64; nf];
    for &(col, lambda) in pairs.iter().take(keep) {
        let mut phi_f: Vec<f64> = (0..nf).map(|row| phi_data[row * n_cols + col]).collect();
        m_ff_csr.matvec(&phi_f, &mut m_phi)?;
        let m_norm: f64 = phi_f.iter().zip(m_phi.iter()).map(|(&a, &b)| a * b).sum();
        if m_norm.is_finite() && m_norm > 0.0 {
            let inv_s = m_norm.sqrt().recip();
            for v in &mut phi_f {
                *v *= inv_s;
            }
        }

        let mut shape = vec![[0.0_f64; 3]; n_nodes];
        for (f_idx, &g_dof) in free_dofs.iter().enumerate() {
            shape[g_dof / 3][g_dof % 3] = phi_f[f_idx];
        }
        frequencies_hz.push(lambda.sqrt() / (2.0 * PI));
        mode_shapes.push(shape);
    }

    Ok(ModalFeaResult {
        frequencies_hz,
        mode_shapes,
    })
}

/// Solves steady-state isotropic heat conduction `K_th T = Q` on a `Tet4` or `Tet10` mesh.
pub fn solve_tet_thermal<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    material.validate()?;
    if material.thermal_conductivity_w_mk <= 0.0 {
        return Err(SimError::InvalidParameter(
            "thermal analysis requires positive thermal_conductivity_w_mk".to_string(),
        ));
    }

    let n_nodes = mesh.nodes.len();
    let mut is_fixed = vec![false; n_nodes];
    let mut t_prescribed = vec![0.0_f64; n_nodes];
    for bc in fixed_temps {
        if !bc.temperature_c.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "non-finite prescribed temperature {}",
                bc.temperature_c
            )));
        }
        for &ni in &bc.nodes {
            if ni >= n_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "FixedTemperatureBc references node {ni} >= {n_nodes}"
                )));
            }
            is_fixed[ni] = true;
            t_prescribed[ni] = bc.temperature_c;
        }
    }

    let free_nodes: Vec<usize> = (0..n_nodes).filter(|&i| !is_fixed[i]).collect();
    let cons_nodes: Vec<usize> = (0..n_nodes).filter(|&i| is_fixed[i]).collect();
    if cons_nodes.is_empty() {
        return Err(SimError::Solver(
            "thermal problem requires at least one fixed temperature boundary condition"
                .to_string(),
        ));
    }

    let k_mm = material.thermal_conductivity_w_mk * W_MK_TO_W_MMK;
    let k_global = assemble_tet_thermal_conductivity(mesh, k_mm)?;
    let q_global = assemble_thermal_fluxes(mesh, heat_fluxes)?;

    if free_nodes.is_empty() {
        let (min_t, max_t) = min_max_slice(&t_prescribed);
        return Ok(ThermalFeaResult {
            temperatures_c: t_prescribed,
            min_temp_c: min_t,
            max_temp_c: max_t,
        });
    }

    let u_c: Vec<f64> = cons_nodes.iter().map(|&i| t_prescribed[i]).collect();
    let (temps, _) = solve_partitioned_static::<R>(
        client,
        &k_global,
        &q_global,
        &free_nodes,
        &cons_nodes,
        &u_c,
        n_nodes,
        dtype,
    )?;

    let (min_temp_c, max_temp_c) = min_max_slice(&temps);
    Ok(ThermalFeaResult {
        temperatures_c: temps,
        min_temp_c,
        max_temp_c,
    })
}

/// Solves linearized structural buckling `(K + lambda K_g) phi = 0` under reference loads,
/// using dense Cholesky reduction for `n_dof <= DIRECT_SOLVE_MAX_DOF` and device-resident
/// shift-invert sparse generalized Lanczos for larger systems.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_buckling<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    num_modes: usize,
    client: &R::Client,
    dtype: DType,
) -> Result<BucklingFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if num_modes == 0 {
        return Err(SimError::InvalidParameter(
            "num_modes must be >= 1".to_string(),
        ));
    }
    validate_mesh_for_fea(mesh)?;
    check_geometric_rigid_body_modes(mesh, bcs)?;
    let d_mat = material.elasticity_matrix()?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_tet_stiffness(mesh, &d_mat, None)?;
    let f_global = assemble_structural_loads(mesh, loads, tractions)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_vals);
    let nf = free_dofs.len();
    if nf == 0 {
        return Err(SimError::Solver(
            "buckling model has zero free degrees of freedom".to_string(),
        ));
    }

    let (full_u, _) = solve_partitioned_static::<R>(
        client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
    )?;
    let k_g_global = assemble_tet_geometric_stiffness(mesh, &d_mat, &full_u)?;

    let global_to_free = build_global_to_free_map(n_dof, &free_dofs);
    let k_ff_csr = k_global.extract_principal_submatrix(&free_dofs, &global_to_free);
    let kg_ff_csr = k_g_global.extract_principal_submatrix(&free_dofs, &global_to_free);

    let device = client.device();
    let mut factors: Vec<f64> = if nf <= DIRECT_SOLVE_MAX_DOF {
        let k_ff = k_ff_csr.to_dense();
        let neg_kg_ff: Vec<f64> = kg_ff_csr.to_dense().into_iter().map(|v| -v).collect();

        let mut inv_sqrt_d = Vec::with_capacity(nf);
        for i in 0..nf {
            let diag = k_ff[i * nf + i];
            if !diag.is_finite() || diag <= 0.0 {
                return Err(SimError::Solver(format!(
                    "non-positive stiffness diagonal {diag} in buckling analysis"
                )));
            }
            inv_sqrt_d.push(diag.sqrt().recip());
        }

        let mut k_hat_v = vec![0.0_f64; nf * nf];
        let mut b_hat_v = vec![0.0_f64; nf * nf];
        for i in 0..nf {
            let di = inv_sqrt_d[i];
            let row = i * nf;
            for j in 0..nf {
                let s = di * inv_sqrt_d[j];
                k_hat_v[row + j] = k_ff[row + j] * s;
                b_hat_v[row + j] = neg_kg_ff[row + j] * s;
            }
        }

        let k_hat_t = tensor_from_f64::<R>(&k_hat_v, &[nf, nf], dtype, device)?;
        let b_hat_t = tensor_from_f64::<R>(&b_hat_v, &[nf, nf], dtype, device)?;

        let (_, a_sym) = cholesky_reduce_symmetric::<R>(client, &k_hat_t, &b_hat_t)?;

        let a_vals = tensor_to_f64(&a_sym)?;
        let a_scale = a_vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !a_scale.is_finite() || a_scale <= 0.0 {
            return Err(SimError::Solver(
                "geometric stiffness matrix is zero under applied reference loads".to_string(),
            ));
        }

        let a_scaled = client.div_scalar(&a_sym.contiguous()?, a_scale)?;
        let eig = client.eig_decompose_symmetric(&a_scaled.contiguous()?)?;
        let mu_scaled = tensor_to_f64(&eig.eigenvalues)?;
        check_finite_slice(&mu_scaled, "buckling eigenvalues")?;

        mu_scaled
            .into_iter()
            .filter_map(|v| {
                let mu = v * a_scale;
                (mu.is_finite() && mu > 1e-12).then_some(mu.recip())
            })
            .collect()
    } else {
        let (k_hat_host, inv_sqrt_d) = k_ff_csr.equilibrate_symmetric()?;
        let kg_hat_host = kg_ff_csr.scale_symmetric_with(&inv_sqrt_d)?;
        let kg_scale = kg_hat_host
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if !kg_scale.is_finite() || kg_scale <= 0.0 {
            return Err(SimError::Solver(
                "geometric stiffness matrix is zero under applied reference loads".to_string(),
            ));
        }
        let kg_scaled_host = kg_hat_host.scaled(kg_scale.recip());
        let k_hat_csr = k_hat_host.to_numr_csr::<R>(dtype, device)?;
        let kg_scaled_csr = kg_scaled_host.to_numr_csr::<R>(dtype, device)?;

        // Estimate dominant spectral radius of K_hat^{-1} (-K_g_scaled) via 5 SPD CG power steps
        // so A_sigma = K_g_scaled - sigma * K_hat is strictly SPD and shifts directly onto the
        // lowest positive compressive buckling load factors.
        let mut v: Vec<f64> = (0..nf)
            .map(|i| (((i.wrapping_mul(17) + 3) % 11) as f64) - 5.0)
            .collect();
        let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
        for x in &mut v {
            *x /= v_norm;
        }
        let mut w = vec![0.0_f64; nf];
        let mut mu_est = 1.0_f64;
        let est_cg_opts = CgOptions {
            max_iter: nf.clamp(200, 1500),
            rtol: 1e-4,
            atol: 1e-10,
            preconditioner: PreconditionerType::Ic0,
        };
        for _ in 0..5 {
            kg_scaled_host.matvec(&v, &mut w)?;
            for x in &mut w {
                *x = -*x;
            }
            let w_norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !w_norm.is_finite() || w_norm <= 1e-30 {
                break;
            }
            let w_t = tensor_from_f64::<R>(&w, &[nf], dtype, device)?;
            let cg_res = client
                .cg(&k_hat_csr, &w_t, None, est_cg_opts.clone())
                .or_else(|_| {
                    client.cg(
                        &k_hat_csr,
                        &w_t,
                        None,
                        CgOptions {
                            preconditioner: PreconditionerType::Jacobi,
                            ..est_cg_opts.clone()
                        },
                    )
                })?;
            let z = tensor_to_f64(&cg_res.solution)?;
            let z_norm = z.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !z_norm.is_finite() || z_norm <= 1e-30 {
                break;
            }
            mu_est = z_norm;
            v = z.into_iter().map(|x| x / z_norm).collect();
        }

        let sigma = -(1.5 * mu_est).max(1.0);
        let k_req = num_modes.min(nf);
        let opts = SparseEigOptions {
            max_iter: 200,
            tol: if dtype == DType::F64 { 1e-10 } else { 1e-5 },
            which: WhichEigenvalues::SmallestReal,
            ncv: Some((2 * k_req + 8).min(nf)),
        };
        let eig = client.sparse_eig_generalized_symmetric(
            &kg_scaled_csr,
            &k_hat_csr,
            k_req,
            sigma,
            opts,
        )?;
        let nu_vals = tensor_to_f64(&eig.eigenvalues)?;
        check_finite_slice(&nu_vals, "buckling eigenvalues")?;

        nu_vals
            .into_iter()
            .filter_map(|nu| {
                let mu = -nu * kg_scale;
                (mu.is_finite() && mu > 1e-12).then_some(mu.recip())
            })
            .collect()
    };

    if factors.is_empty() {
        return Err(SimError::Solver(
            "no positive compressive buckling load factors found under applied loads".to_string(),
        ));
    }
    factors.sort_by(f64::total_cmp);
    factors.truncate(num_modes);

    Ok(BucklingFeaResult {
        critical_load_factors: factors,
    })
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
    let filter_weights: Vec<Vec<(usize, f64)>> = if cfg.filter_radius_mm > 0.0 {
        let r_max = cfg.filter_radius_mm;
        (0..n_elems)
            .map(|i| {
                let ci = elem_centroids[i];
                let mut nbrs = Vec::new();
                for (j, &cj) in elem_centroids.iter().enumerate() {
                    let d = norm3(sub3(ci, cj));
                    let w = r_max - d;
                    if w > 0.0 {
                        nbrs.push((j, w));
                    }
                }
                nbrs
            })
            .collect()
    } else {
        (0..n_elems).map(|i| vec![(i, 1.0)]).collect()
    };

    let rho_min = 1e-3_f64;
    let mut rho = vec![cfg.volume_fraction; n_elems];
    let mut initial_compliance = 0.0_f64;
    let mut iterations = 0usize;
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];

    for iter in 0..cfg.max_iterations {
        let scales: Vec<f64> = rho
            .iter()
            .map(|&r| rho_min + (1.0 - rho_min) * r.powf(cfg.penalty))
            .collect();
        let k_global =
            assemble_tet_stiffness_from_precomputed(&mesh.elements, &elem_kes, &scales, n_dof);
        let (full_u, _) = solve_partitioned_static::<R>(
            client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, dtype,
        )?;

        let mut comp = 0.0_f64;
        let mut dc = vec![0.0_f64; n_elems];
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

        // Mesh-independent sensitivity filter.
        let dc_filtered: Vec<f64> = (0..n_elems)
            .map(|i| {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for &(j, w) in &filter_weights[i] {
                    num += w * rho[j] * dc[j];
                    den += w;
                }
                num / (rho[i].max(1e-9) * den.max(1e-30))
            })
            .collect();

        // Optimality Criteria (OC) update via bisection on volume constraint Lagrange multiplier.
        let move_lim = 0.2_f64;
        let eta = 0.5_f64;
        let mut l1 = 0.0_f64;
        let mut l2 = 1e12_f64;
        let mut rho_new = rho.clone();
        let target_vol = cfg.volume_fraction * total_vol;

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

        let max_change = rho
            .iter()
            .zip(rho_new.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        rho = rho_new;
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

/// Bridges an 8-node hexahedral mesh (`mm`, `MPa`, `N`) into [`femr::solver::solve_static`] (`m`, `Pa`, `N`)
/// and recovers millimeter displacements and MPa Von Mises stresses.
pub fn bridge_hex8_static_femr<R>(
    nodes_mm: &[[f64; 3]],
    elements: &[[usize; 8]],
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if nodes_mm.is_empty() || elements.is_empty() {
        return Err(SimError::InvalidParameter(
            "Hex8 femr bridge requires non-empty nodes and elements".to_string(),
        ));
    }
    for elem in elements {
        if elem.iter().any(|&idx| idx >= nodes_mm.len()) {
            return Err(SimError::InvalidParameter(
                "Hex8 element references out-of-range node index".to_string(),
            ));
        }
    }
    check_boundary_conditions(nodes_mm.len(), bcs)?;
    let d_mat = material.elasticity_matrix()?;

    let mut model = StructuralModel::new();
    let mat_id = FemrMaterialId::new(1);
    model.add_material(FemrMaterial::new(
        mat_id,
        "CalibrIsotropic",
        MaterialKind::Isotropic {
            elastic_modulus_pa: material.youngs_modulus_mpa * MPA_TO_PA,
            poisson_ratio: material.poisson_ratio,
            density_kg_m3: material.density_kg_m3,
            thermal_coeff_per_k: 0.0,
        },
    )?)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(nodes_mm.len(), bcs)?;
    let mut prescribed_map: BTreeMap<FemrNodeId, [Option<f64>; 6]> = BTreeMap::new();
    let mut has_nonzero_prescribed = false;

    for (idx, &p_mm) in nodes_mm.iter().enumerate() {
        let nid = FemrNodeId::new(idx as u32 + 1);
        let f = fixed_mask[idx];
        let restraint = DofMask {
            ux: f[0],
            uy: f[1],
            uz: f[2],
            rx: false,
            ry: false,
            rz: false,
        };
        model.add_node(FemrNode::with_restraint(
            nid,
            [p_mm[0] * MM_TO_M, p_mm[1] * MM_TO_M, p_mm[2] * MM_TO_M],
            restraint,
        ))?;

        if f[0] || f[1] || f[2] {
            let mut slot = [None; 6];
            for d in 0..3 {
                if f[d] {
                    let v_m = prescribed_vals[idx][d] * MM_TO_M;
                    if v_m != 0.0 {
                        has_nonzero_prescribed = true;
                    }
                    slot[d] = Some(v_m);
                }
            }
            prescribed_map.insert(nid, slot);
        }
    }

    for (eid, elem) in elements.iter().enumerate() {
        let nids = [
            FemrNodeId::new(elem[0] as u32 + 1),
            FemrNodeId::new(elem[1] as u32 + 1),
            FemrNodeId::new(elem[2] as u32 + 1),
            FemrNodeId::new(elem[3] as u32 + 1),
            FemrNodeId::new(elem[4] as u32 + 1),
            FemrNodeId::new(elem[5] as u32 + 1),
            FemrNodeId::new(elem[6] as u32 + 1),
            FemrNodeId::new(elem[7] as u32 + 1),
        ];
        model.add_element(FemrElement::new(
            FemrElementId::new(eid as u32 + 1),
            ElementKind::Hex8 {
                nodes: nids,
                material: mat_id,
            },
        ))?;
    }

    let mut load_case = LoadCase::new(LoadCaseId::new(1), "CalibrSimStatic");
    for load in loads {
        if load.node >= nodes_mm.len() {
            return Err(SimError::InvalidParameter(format!(
                "NodalLoad references node {} >= {}",
                load.node,
                nodes_mm.len()
            )));
        }
        load_case.nodal_loads.push(FemrNodalLoad {
            node: FemrNodeId::new(load.node as u32 + 1),
            forces_nm: [
                load.force_n[0],
                load.force_n[1],
                load.force_n[2],
                0.0,
                0.0,
                0.0,
            ],
        });
    }

    let solver_cfg = SolverConfig {
        dtype,
        mass_formulation: MassFormulation::Consistent,
    };
    let sol = if has_nonzero_prescribed {
        solve_static_with_prescribed::<R>(
            client,
            &model,
            &load_case,
            Some(&prescribed_map),
            &solver_cfg,
        )?
    } else {
        solve_static::<R>(client, &model, &load_case, &solver_cfg)?
    };

    let mut displacements_mm = Vec::with_capacity(nodes_mm.len());
    for idx in 0..nodes_mm.len() {
        let d = sol.displacement(FemrNodeId::new(idx as u32 + 1))?;
        displacements_mm.push([d[0] * M_TO_MM, d[1] * M_TO_MM, d[2] * M_TO_MM]);
    }

    let mut element_von_mises_mpa = Vec::with_capacity(elements.len());
    let mut nodal_stress_acc = vec![[0.0_f64; 6]; nodes_mm.len()];
    let mut nodal_stress_cnt = vec![0usize; nodes_mm.len()];

    for elem in elements {
        let mut coords = [[0.0_f64; 3]; 8];
        let mut u_elem = [0.0_f64; 24];
        for (a, &ni) in elem.iter().enumerate() {
            coords[a] = nodes_mm[ni];
            u_elem[3 * a] = displacements_mm[ni][0];
            u_elem[3 * a + 1] = displacements_mm[ni][1];
            u_elem[3 * a + 2] = displacements_mm[ni][2];
        }
        let s_center = hex8_element_stress(&coords, &u_elem, &d_mat, 0.0, 0.0, 0.0)?;
        element_von_mises_mpa.push(von_mises_stress(s_center));
        for &ni in elem {
            for k in 0..6 {
                nodal_stress_acc[ni][k] += s_center[k];
            }
            nodal_stress_cnt[ni] += 1;
        }
    }

    let nodal_stress_mpa = finalize_nodal_stress_average(nodal_stress_acc, nodal_stress_cnt);

    let max_von_mises_mpa = element_von_mises_mpa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    Ok(StaticFeaResult {
        displacements_mm,
        element_von_mises_mpa,
        nodal_stress_mpa,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa,
        equilibrium_residual: sol.equilibrium_residual,
    })
}

pub(crate) fn validate_mesh_for_fea(mesh: &TetMesh) -> Result<(), SimError> {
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

pub(crate) type DirichletMaps = (Vec<[bool; 3]>, Vec<[f64; 3]>);

pub(crate) fn collect_dirichlet_maps(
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

pub(crate) fn partition_structural_dofs(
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

/// Assembles the global 3D linear-elastic stiffness matrix in Compressed Sparse Row (CSR) format.
pub fn assemble_tet_stiffness_csr(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
) -> Result<CsrMatrix, SimError> {
    validate_mesh_for_fea(mesh)?;
    let d_mat = material.elasticity_matrix()?;
    assemble_tet_stiffness(mesh, &d_mat, None)
}

fn build_global_to_free_map(n_dof: usize, free: &[usize]) -> Vec<Option<usize>> {
    let mut map = vec![None; n_dof];
    for (f_idx, &g_dof) in free.iter().enumerate() {
        map[g_dof] = Some(f_idx);
    }
    map
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_partitioned_static<R>(
    client: &R::Client,
    k_global: &CsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    dtype: DType,
) -> Result<(Vec<f64>, f64), SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let nf = free.len();
    let mut full_u = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u[g] = val;
    }
    if nf == 0 {
        return Ok((full_u, 0.0));
    }

    let global_to_free = build_global_to_free_map(n_dof, free);
    let k_ff = k_global.extract_principal_submatrix(free, &global_to_free);
    let mut rhs: Vec<f64> = free.iter().map(|&g| f_global[g]).collect();

    if !cons.is_empty() && u_c.iter().any(|&v| v != 0.0) {
        k_global.subtract_constrained_rhs(free, &full_u, &mut rhs);
    }

    let u_f = solve_spd_csr_numr::<R>(client, &k_ff, &rhs, dtype)?;
    for (&g, &val) in free.iter().zip(u_f.iter()) {
        full_u[g] = val;
    }

    let mut ku = vec![0.0_f64; nf];
    k_ff.matvec(&u_f, &mut ku)?;
    let res_sq: f64 = ku
        .iter()
        .zip(rhs.iter())
        .map(|(&kui, &rhsi)| (kui - rhsi) * (kui - rhsi))
        .sum();

    Ok((full_u, res_sq.sqrt()))
}

#[allow(clippy::too_many_arguments)]
fn solve_partitioned_static_with_config<R>(
    client: &R::Client,
    k_global: &CsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    config: &StaticSolverConfig,
    dtype: DType,
) -> Result<(Vec<f64>, f64), SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let nf = free.len();
    let mut full_u = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u[g] = val;
    }
    if nf == 0 {
        return Ok((full_u, 0.0));
    }

    let global_to_free = build_global_to_free_map(n_dof, free);
    let k_ff = k_global.extract_principal_submatrix(free, &global_to_free);
    let mut rhs: Vec<f64> = free.iter().map(|&g| f_global[g]).collect();

    if !cons.is_empty() && u_c.iter().any(|&v| v != 0.0) {
        k_global.subtract_constrained_rhs(free, &full_u, &mut rhs);
    }

    let u_f = solve_spd_csr_with_preconditioner::<R>(
        client,
        &k_ff,
        &rhs,
        config.preconditioner.to_numr(),
        config.tolerance,
        config.max_iterations,
        dtype,
    )?;
    for (&g, &val) in free.iter().zip(u_f.iter()) {
        full_u[g] = val;
    }

    let mut ku = vec![0.0_f64; nf];
    k_ff.matvec(&u_f, &mut ku)?;
    let res_sq: f64 = ku
        .iter()
        .zip(rhs.iter())
        .map(|(&kui, &rhsi)| (kui - rhsi) * (kui - rhsi))
        .sum();

    Ok((full_u, res_sq.sqrt()))
}

fn cholesky_reduce_symmetric<R>(
    client: &R::Client,
    metric_t: &Tensor<R>,
    rhs_t: &Tensor<R>,
) -> Result<(Tensor<R>, Tensor<R>), SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let chol = client.cholesky_decompose(&metric_t.contiguous()?)?;
    let l = chol.l.contiguous()?;
    let x = client.solve_triangular_lower(&l, &rhs_t.contiguous()?, false)?;
    let x_t = x.t()?.contiguous()?;
    let z = client.solve_triangular_lower(&l, &x_t, false)?;
    let a = z.t()?.contiguous()?;
    let a_t = a.t()?.contiguous()?;
    let a_sym = client.mul_scalar(&client.add(&a, &a_t)?, 0.5)?;
    Ok((l, a_sym))
}

pub(crate) fn gather_elem_u(elem: &[usize], full_u: &[f64], u_e: &mut [f64]) {
    for (a, &ni) in elem.iter().enumerate() {
        u_e[3 * a] = full_u[3 * ni];
        u_e[3 * a + 1] = full_u[3 * ni + 1];
        u_e[3 * a + 2] = full_u[3 * ni + 2];
    }
}

fn finalize_nodal_stress_average(nodal_sum: Vec<[f64; 6]>, nodal_cnt: Vec<usize>) -> Vec<[f64; 6]> {
    let mut nodal_stress_mpa = Vec::with_capacity(nodal_sum.len());
    for (sum, cnt) in nodal_sum.into_iter().zip(nodal_cnt) {
        if cnt > 0 {
            let inv = (cnt as f64).recip();
            nodal_stress_mpa.push([
                sum[0] * inv,
                sum[1] * inv,
                sum[2] * inv,
                sum[3] * inv,
                sum[4] * inv,
                sum[5] * inv,
            ]);
        } else {
            nodal_stress_mpa.push([0.0; 6]);
        }
    }
    nodal_stress_mpa
}

pub(crate) fn tet4_linear_grads(coords: &[[f64; 3]; 4]) -> Result<(f64, [[f64; 3]; 4]), SimError> {
    let det6 = tet_det4(coords[0], coords[1], coords[2], coords[3]);
    let vol = det6 / 6.0;
    if !vol.is_finite() || vol <= 0.0 {
        return Err(SimError::MeshQuality(format!(
            "degenerate or inverted Tet4 element (volume = {vol})"
        )));
    }
    // Column i of J is coords[i+1] - coords[0]; row k of (J^{-T}) gives dN_{k+1}/dx_p,
    // and dN_0/dx_p = -(dN_1 + dN_2 + dN_3)/dx_p.
    let e1 = sub3(coords[1], coords[0]);
    let e2 = sub3(coords[2], coords[0]);
    let e3 = sub3(coords[3], coords[0]);
    let inv_det = det6.recip();
    let g1 = scale3(cross3(e2, e3), inv_det);
    let g2 = scale3(cross3(e3, e1), inv_det);
    let g3 = scale3(cross3(e1, e2), inv_det);
    let g0 = [
        -(g1[0] + g2[0] + g3[0]),
        -(g1[1] + g2[1] + g3[1]),
        -(g1[2] + g2[2] + g3[2]),
    ];
    Ok((vol, [g0, g1, g2, g3]))
}

pub(crate) fn b_matrix_at_grads(grads: &[[f64; 3]], b_out: &mut [f64]) {
    let edof = grads.len() * 3;
    b_out.fill(0.0);
    for (a, &[gx, gy, gz]) in grads.iter().enumerate() {
        let c = 3 * a;
        b_out[c] = gx;
        b_out[edof + c + 1] = gy;
        b_out[2 * edof + c + 2] = gz;
        b_out[3 * edof + c] = gy;
        b_out[3 * edof + c + 1] = gx;
        b_out[4 * edof + c + 1] = gz;
        b_out[4 * edof + c + 2] = gy;
        b_out[5 * edof + c] = gz;
        b_out[5 * edof + c + 2] = gx;
    }
}

pub(crate) fn add_bt_d_b(b: &[f64], d_mat: &[[f64; 6]; 6], dv: f64, edof: usize, ke: &mut [f64]) {
    let mut db = vec![0.0_f64; 6 * edof];
    for (r, d_row) in d_mat.iter().enumerate() {
        let db_off = r * edof;
        for (m, &d_rm) in d_row.iter().enumerate() {
            let drm = d_rm * dv;
            if drm == 0.0 {
                continue;
            }
            let b_off = m * edof;
            for c in 0..edof {
                db[db_off + c] += drm * b[b_off + c];
            }
        }
    }

    for i in 0..edof {
        let ke_off = i * edof;
        for m in 0..6 {
            let b_mi = b[m * edof + i];
            if b_mi == 0.0 {
                continue;
            }
            let db_off = m * edof;
            for j in i..edof {
                ke[ke_off + j] += b_mi * db[db_off + j];
            }
        }
    }
}

fn symmetrize_upper_to_lower(ke: &mut [f64], edof: usize) {
    for i in 0..edof {
        for j in (i + 1)..edof {
            ke[j * edof + i] = ke[i * edof + j];
        }
    }
}

fn tet_element_stiffness(
    mesh: &TetMesh,
    elem: &[usize],
    d_mat: &[[f64; 6]; 6],
) -> Result<(Vec<f64>, f64, [f64; 3]), SimError> {
    let c0 = mesh.nodes[elem[0]];
    let c1 = mesh.nodes[elem[1]];
    let c2 = mesh.nodes[elem[2]];
    let c3 = mesh.nodes[elem[3]];
    let centroid = [
        0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
        0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
        0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
    ];

    match mesh.order {
        ElementOrder::Tet4 => {
            let (vol, grads) = tet4_linear_grads(&[c0, c1, c2, c3])?;
            let edof = 12;
            let mut b = vec![0.0_f64; 6 * edof];
            let mut ke = vec![0.0_f64; edof * edof];
            b_matrix_at_grads(&grads, &mut b);
            add_bt_d_b(&b, d_mat, vol, edof, &mut ke);
            symmetrize_upper_to_lower(&mut ke, edof);
            Ok((ke, vol, centroid))
        }
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            let mut coords = [[0.0_f64; 3]; 10];
            for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                *slot = mesh.nodes[ni];
            }
            let edof = 30;
            let mut b = vec![0.0_f64; 6 * edof];
            let mut ke = vec![0.0_f64; edof * edof];
            let mut vol = 0.0_f64;
            for (l, w_ref) in tet_gauss4() {
                let (det_j, _, grads) = tet10_eval_jacobian(&coords, l);
                if !det_j.is_finite() || det_j <= 0.0 {
                    return Err(SimError::MeshQuality(format!(
                        "non-positive Gauss Jacobian determinant {det_j} in Tet10 element"
                    )));
                }
                let dv = det_j * w_ref;
                vol += dv;
                b_matrix_at_grads(&grads, &mut b);
                add_bt_d_b(&b, d_mat, dv, edof, &mut ke);
            }
            symmetrize_upper_to_lower(&mut ke, edof);
            Ok((ke, vol, centroid))
        }
    }
}

fn assemble_tet_stiffness(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    scales: Option<&[f64]>,
) -> Result<CsrMatrix, SimError> {
    let n_dof = mesh.nodes.len() * 3;
    let mut builder = CsrBuilder::new(n_dof, n_dof);
    for (ei, elem) in mesh.elements.iter().enumerate() {
        let (ke, _, _) = tet_element_stiffness(mesh, elem, d_mat)?;
        let scale = scales.map_or(1.0, |s| s[ei]);
        scatter_element_matrix_csr(elem, &ke, scale, 3, &mut builder);
    }
    Ok(builder.build())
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

fn scatter_element_matrix_csr(
    elem: &[usize],
    ke: &[f64],
    scale: f64,
    dofs_per_node: usize,
    builder: &mut CsrBuilder,
) {
    let nen = elem.len();
    let edof = nen * dofs_per_node;
    for (a, &na) in elem.iter().enumerate() {
        let ga_base = na * dofs_per_node;
        for da in 0..dofs_per_node {
            let la = a * dofs_per_node + da;
            let ga = ga_base + da;
            let l_row = la * edof;
            for (b, &nb) in elem.iter().enumerate() {
                let gb_base = nb * dofs_per_node;
                for db in 0..dofs_per_node {
                    let lb = b * dofs_per_node + db;
                    builder.add(ga, gb_base + db, scale * ke[l_row + lb]);
                }
            }
        }
    }
}

fn assemble_tet_consistent_mass(mesh: &TetMesh, rho_tonne_mm3: f64) -> Result<CsrMatrix, SimError> {
    let n_dof = mesh.nodes.len() * 3;
    let mut builder = CsrBuilder::new(n_dof, n_dof);

    match mesh.order {
        ElementOrder::Tet4 => {
            for elem in &mesh.elements {
                let vol = tet_det4(
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ) / 6.0;
                if !vol.is_finite() || vol <= 0.0 {
                    return Err(SimError::MeshQuality(
                        "non-positive Tet4 volume in mass assembly".to_string(),
                    ));
                }
                let m_tot = rho_tonne_mm3 * vol;
                let diag = m_tot / 10.0;
                let off = m_tot / 20.0;
                for (a, &na) in elem.iter().enumerate() {
                    for (b, &nb) in elem.iter().enumerate() {
                        let w = if a == b { diag } else { off };
                        for d in 0..3 {
                            builder.add(3 * na + d, 3 * nb + d, w);
                        }
                    }
                }
            }
        }
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            // 4x3x3 = 36-point Duffy-Gauss-Legendre quadrature integrates degree-4 N_i * N_j * det(J)
            // cleanly with strictly positive weights on both straight and curved Tet10.
            let duffy_pts = tet_duffy_4x3x3_points();
            for elem in &mesh.elements {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                let mut m_scalar = [[0.0_f64; 10]; 10];
                for &(l, w_ref) in &duffy_pts {
                    let (det_j, n, _) = tet10_eval_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(SimError::MeshQuality(format!(
                            "non-positive Gauss Jacobian {det_j} in Tet10 mass integration"
                        )));
                    }
                    let dm = rho_tonne_mm3 * det_j * w_ref;
                    for i in 0..10 {
                        let ni_dm = n[i] * dm;
                        for j in i..10 {
                            m_scalar[i][j] += ni_dm * n[j];
                        }
                    }
                }
                for i in 0..10 {
                    for j in i..10 {
                        let val = m_scalar[i][j];
                        for d in 0..3 {
                            let gi = 3 * elem[i] + d;
                            let gj = 3 * elem[j] + d;
                            builder.add(gi, gj, val);
                            if i != j {
                                builder.add(gj, gi, val);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(builder.build())
}

fn assemble_tet_thermal_conductivity(mesh: &TetMesh, k_w_mmk: f64) -> Result<CsrMatrix, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut builder = CsrBuilder::new(n_nodes, n_nodes);

    for elem in &mesh.elements {
        match mesh.order {
            ElementOrder::Tet4 => {
                let (vol, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                let c = k_w_mmk * vol;
                for i in 0..4 {
                    for j in 0..4 {
                        builder.add(elem[i], elem[j], c * dot3(grads[i], grads[j]));
                    }
                }
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, _, grads) = tet10_eval_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(SimError::MeshQuality(
                            "non-positive Jacobian in Tet10 thermal conductivity".to_string(),
                        ));
                    }
                    let c = k_w_mmk * det_j * w_ref;
                    for i in 0..10 {
                        for j in 0..10 {
                            builder.add(elem[i], elem[j], c * dot3(grads[i], grads[j]));
                        }
                    }
                }
            }
        }
    }
    Ok(builder.build())
}

fn assemble_tet_geometric_stiffness(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    full_u: &[f64],
) -> Result<CsrMatrix, SimError> {
    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let mut builder = CsrBuilder::new(n_dof, n_dof);
    let max_nen = mesh.elements.iter().map(Vec::len).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_nen * 3];
    let mut kg_scalar = vec![0.0_f64; max_nen * max_nen];
    let mut b = vec![0.0_f64; 6 * max_nen * 3];

    for elem in &mesh.elements {
        let nen = elem.len();
        let edof = nen * 3;
        gather_elem_u(elem, full_u, &mut u_e[..edof]);
        kg_scalar[..nen * nen].fill(0.0);
        let b_slice = &mut b[..6 * edof];
        let kg_slice = &mut kg_scalar[..nen * nen];

        match mesh.order {
            ElementOrder::Tet4 => {
                let (vol, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                b_matrix_at_grads(&grads, b_slice);
                let sigma = stress_from_b(b_slice, d_mat, &u_e[..edof], edof);
                accumulate_geom_stiff_gp(&grads, sigma, vol, nen, kg_slice);
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                for (l, w_ref) in tet_gauss4() {
                    let (det_j, _, grads) = tet10_eval_jacobian(&coords, l);
                    if !det_j.is_finite() || det_j <= 0.0 {
                        return Err(SimError::MeshQuality(
                            "non-positive Jacobian in Tet10 geometric stiffness".to_string(),
                        ));
                    }
                    b_matrix_at_grads(&grads, b_slice);
                    let sigma = stress_from_b(b_slice, d_mat, &u_e[..edof], edof);
                    accumulate_geom_stiff_gp(&grads, sigma, det_j * w_ref, nen, kg_slice);
                }
            }
        }

        for i in 0..nen {
            for j in 0..nen {
                let val = kg_slice[i * nen + j];
                for d in 0..3 {
                    builder.add(3 * elem[i] + d, 3 * elem[j] + d, val);
                }
            }
        }
    }
    Ok(builder.build())
}

fn accumulate_geom_stiff_gp(
    grads: &[[f64; 3]],
    sigma: [f64; 6],
    dv: f64,
    nen: usize,
    kg_scalar: &mut [f64],
) {
    let s = [
        [sigma[0], sigma[3], sigma[5]],
        [sigma[3], sigma[1], sigma[4]],
        [sigma[5], sigma[4], sigma[2]],
    ];
    for i in 0..nen {
        let gi = grads[i];
        let sgi = [
            s[0][0] * gi[0] + s[0][1] * gi[1] + s[0][2] * gi[2],
            s[1][0] * gi[0] + s[1][1] * gi[1] + s[1][2] * gi[2],
            s[2][0] * gi[0] + s[2][1] * gi[1] + s[2][2] * gi[2],
        ];
        for j in 0..nen {
            kg_scalar[i * nen + j] += dot3(grads[j], sgi) * dv;
        }
    }
}

pub(crate) fn assemble_structural_loads(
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

fn assemble_thermal_fluxes(
    mesh: &TetMesh,
    heat_fluxes: &[SurfaceHeatFlux],
) -> Result<Vec<f64>, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut q_global = vec![0.0_f64; n_nodes];
    let mids = mesh.edge_midside_lookup();

    for flux in heat_fluxes {
        if !flux.flux_w_m2.is_finite() {
            return Err(SimError::InvalidParameter(
                "SurfaceHeatFlux contains non-finite flux_w_m2".to_string(),
            ));
        }
        let q_mm2 = flux.flux_w_m2 * W_M2_TO_W_MM2;
        for &tri in &flux.triangles {
            if tri.iter().any(|&n| n >= n_nodes) {
                return Err(SimError::InvalidParameter(
                    "SurfaceHeatFlux triangle references out-of-range node".to_string(),
                ));
            }
            integrate_surface_triangle_load(mesh, &mids, tri, [q_mm2, 0.0, 0.0], 1, &mut q_global)?;
        }
    }
    Ok(q_global)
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

fn stress_from_b(b: &[f64], d_mat: &[[f64; 6]; 6], u_e: &[f64], edof: usize) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (r, eps_slot) in eps.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for (c, &u_val) in u_e.iter().enumerate().take(edof) {
            s += b[off + c] * u_val;
        }
        *eps_slot = s;
    }
    let mut sig = [0.0_f64; 6];
    for (d_row, sig_slot) in d_mat.iter().zip(sig.iter_mut()) {
        let mut s = 0.0_f64;
        for (&d_val, &e_val) in d_row.iter().zip(eps.iter()) {
            s += d_val * e_val;
        }
        *sig_slot = s;
    }
    sig
}

pub(crate) fn recover_tet_stresses(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    full_u: &[f64],
) -> Result<(Vec<f64>, Vec<[f64; 6]>), SimError> {
    let n_nodes = mesh.nodes.len();
    let mut elem_vm = Vec::with_capacity(mesh.elements.len());
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];

    let s5 = 5.0_f64.sqrt();
    let extrap_diag = (1.0 + 3.0 * s5) / 4.0;
    let extrap_off = (1.0 - s5) / 4.0;
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];
    let mut b = vec![0.0_f64; 6 * max_edof];

    for elem in &mesh.elements {
        let nen = elem.len();
        let edof = nen * 3;
        gather_elem_u(elem, full_u, &mut u_e[..edof]);
        let b_slice = &mut b[..6 * edof];

        match mesh.order {
            ElementOrder::Tet4 => {
                let (_, grads) = tet4_linear_grads(&[
                    mesh.nodes[elem[0]],
                    mesh.nodes[elem[1]],
                    mesh.nodes[elem[2]],
                    mesh.nodes[elem[3]],
                ])?;
                b_matrix_at_grads(&grads, b_slice);
                let s = stress_from_b(b_slice, d_mat, &u_e[..edof], edof);
                elem_vm.push(von_mises_stress(s));
                for &ni in elem {
                    for k in 0..6 {
                        nodal_sum[ni][k] += s[k];
                    }
                    nodal_cnt[ni] += 1;
                }
            }
            ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
                let mut coords = [[0.0_f64; 3]; 10];
                for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
                    *slot = mesh.nodes[ni];
                }
                let mut gp_sig = [[0.0_f64; 6]; 4];
                let mut max_gp_vm = 0.0_f64;
                for (g, (l, _)) in tet_gauss4().iter().enumerate() {
                    let (_, _, grads) = tet10_eval_jacobian(&coords, *l);
                    b_matrix_at_grads(&grads, b_slice);
                    let sig = stress_from_b(b_slice, d_mat, &u_e[..edof], edof);
                    gp_sig[g] = sig;
                    max_gp_vm = max_gp_vm.max(von_mises_stress(sig));
                }
                elem_vm.push(max_gp_vm);

                // Superconvergent extrapolation from the 4 Gauss points to the 4 corner vertices,
                // then linear midpoint interpolation to the 6 edge midside nodes.
                let mut corner_sig = [[0.0_f64; 6]; 4];
                for (c, corner_row) in corner_sig.iter_mut().enumerate() {
                    for (k, corner_k) in corner_row.iter_mut().enumerate() {
                        let mut val = 0.0_f64;
                        for (g, gp_row) in gp_sig.iter().enumerate() {
                            let w = if g == c { extrap_diag } else { extrap_off };
                            val += w * gp_row[k];
                        }
                        *corner_k = val;
                        nodal_sum[elem[c]][k] += val;
                    }
                    nodal_cnt[elem[c]] += 1;
                }

                let edge_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
                for (m_off, &(a, b_idx)) in edge_pairs.iter().enumerate() {
                    let ni = elem[4 + m_off];
                    for (sum_k, (&ca, &cb)) in nodal_sum[ni]
                        .iter_mut()
                        .zip(corner_sig[a].iter().zip(corner_sig[b_idx].iter()))
                    {
                        *sum_k += 0.5 * (ca + cb);
                    }
                    nodal_cnt[ni] += 1;
                }
            }
        }
    }

    let nodal_stress_mpa = finalize_nodal_stress_average(nodal_sum, nodal_cnt);
    Ok((elem_vm, nodal_stress_mpa))
}

#[inline]
pub(crate) fn von_mises_stress(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let term = 0.5
        * ((sxx - syy) * (sxx - syy)
            + (syy - szz) * (syy - szz)
            + (szz - sxx) * (szz - sxx)
            + 6.0 * (sxy * sxy + syz * syz + sxz * sxz));
    term.max(0.0).sqrt()
}

fn quadratic_form_slice(mat: &[f64], vec: &[f64], n: usize) -> f64 {
    let mut sum = 0.0_f64;
    for (i, &vi) in vec.iter().enumerate() {
        let row = i * n;
        let mut rdot = 0.0_f64;
        for (j, &vj) in vec.iter().enumerate() {
            rdot += mat[row + j] * vj;
        }
        sum += vi * rdot;
    }
    sum
}

fn min_max_slice(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

fn tet_duffy_4x3x3_points() -> Vec<([f64; 4], f64)> {
    // 4-pt GL on [0, 1] for u (exact degree 7 >= 6), 3-pt GL on [0, 1] for v, w (exact degree 5).
    let xi4 = [
        -0.8611363115940526_f64,
        -0.3399810435848563,
        0.3399810435848563,
        0.8611363115940526,
    ];
    let wi4 = [
        0.34785484513745385_f64,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    ];
    let s35 = (3.0_f64 / 5.0).sqrt();
    let x3 = [0.5 - 0.5 * s35, 0.5, 0.5 + 0.5 * s35];
    let w3 = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

    let mut pts = Vec::with_capacity(36);
    for (&xq, &wq) in xi4.iter().zip(wi4.iter()) {
        let u = 0.5 * (1.0 + xq);
        let wu = 0.5 * wq;
        let r = 1.0 - u;
        for (&v, &wv) in x3.iter().zip(w3.iter()) {
            let s = u * (1.0 - v);
            for (&w, &ww) in x3.iter().zip(w3.iter()) {
                let t = u * v * w;
                let l0 = 1.0 - r - s - t;
                let weight = wu * wv * ww * u * u * v;
                pts.push(([l0, r, s, t], weight));
            }
        }
    }
    pts
}

// =========================================================================
// Shared Hex8 Iso-parametric Helpers (used by `bridge_hex8_static_femr` & `fcm.rs`)
// =========================================================================

const HEX8_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

pub(crate) fn hex8_shape_dref(r: f64, s: f64, t: f64) -> ([f64; 8], [[f64; 3]; 8]) {
    let mut n = [0.0_f64; 8];
    let mut dn = [[0.0_f64; 3]; 8];
    for (i, &[ri, si, ti]) in HEX8_CORNERS.iter().enumerate() {
        let fr = 1.0 + ri * r;
        let fs = 1.0 + si * s;
        let ft = 1.0 + ti * t;
        n[i] = 0.125 * fr * fs * ft;
        dn[i][0] = 0.125 * ri * fs * ft;
        dn[i][1] = 0.125 * fr * si * ft;
        dn[i][2] = 0.125 * fr * fs * ti;
    }
    (n, dn)
}

pub(crate) fn hex8_cartesian_stiffness_subbox(
    dx: f64,
    dy: f64,
    dz: f64,
    d_mat: &[[f64; 6]; 6],
    r_bounds: [f64; 2],
    s_bounds: [f64; 2],
    t_bounds: [f64; 2],
) -> Vec<f64> {
    let g = 1.0 / 3.0_f64.sqrt();
    let gp2 = [-g, g];

    let hr = 0.5 * (r_bounds[1] - r_bounds[0]);
    let cr = 0.5 * (r_bounds[0] + r_bounds[1]);
    let hs = 0.5 * (s_bounds[1] - s_bounds[0]);
    let cs = 0.5 * (s_bounds[0] + s_bounds[1]);
    let ht = 0.5 * (t_bounds[1] - t_bounds[0]);
    let ct = 0.5 * (t_bounds[0] + t_bounds[1]);

    // For Cartesian box cell [0, dx] x [0, dy] x [0, dz], J = diag(dx/2, dy/2, dz/2).
    let inv_rx = 2.0 / dx;
    let inv_sy = 2.0 / dy;
    let inv_tz = 2.0 / dz;
    let det_j_cell = 0.125 * dx * dy * dz;
    let sub_vol_factor = hr * hs * ht * det_j_cell;

    let mut ke = vec![0.0_f64; 24 * 24];
    let mut b = vec![0.0_f64; 6 * 24];
    let mut grads = [[0.0_f64; 3]; 8];

    for &gr in &gp2 {
        let r = cr + hr * gr;
        for &gs in &gp2 {
            let s = cs + hs * gs;
            for &gt in &gp2 {
                let t = ct + ht * gt;
                let (_, dn) = hex8_shape_dref(r, s, t);
                for a in 0..8 {
                    grads[a] = [dn[a][0] * inv_rx, dn[a][1] * inv_sy, dn[a][2] * inv_tz];
                }
                b_matrix_at_grads(&grads, &mut b);
                add_bt_d_b(&b, d_mat, sub_vol_factor, 24, &mut ke);
            }
        }
    }
    symmetrize_upper_to_lower(&mut ke, 24);
    ke
}

pub(crate) fn hex8_element_stress(
    coords: &[[f64; 3]; 8],
    u_elem: &[f64; 24],
    d_mat: &[[f64; 6]; 6],
    r: f64,
    s: f64,
    t: f64,
) -> Result<[f64; 6], SimError> {
    let (_, dn_ref) = hex8_shape_dref(r, s, t);
    let mut jac = [[0.0_f64; 3]; 3];
    for (node, dnr) in coords.iter().zip(dn_ref.iter()) {
        for phys in 0..3 {
            for rk in 0..3 {
                jac[phys][rk] += node[phys] * dnr[rk];
            }
        }
    }

    let (det, inv_opt) = invert_jac_3x3_t(jac);
    if !det.is_finite() || det <= 0.0 {
        return Err(SimError::MeshQuality(format!(
            "degenerate Hex8 Jacobian determinant {det}"
        )));
    }
    let Some(inv_jac_t) = inv_opt else {
        return Err(SimError::MeshQuality(format!(
            "degenerate Hex8 Jacobian determinant {det}"
        )));
    };

    let mut grads = [[0.0_f64; 3]; 8];
    for (g_slot, dnr) in grads.iter_mut().zip(dn_ref.iter()) {
        for phys in 0..3 {
            g_slot[phys] = inv_jac_t[phys][0] * dnr[0]
                + inv_jac_t[phys][1] * dnr[1]
                + inv_jac_t[phys][2] * dnr[2];
        }
    }
    let mut b = vec![0.0_f64; 6 * 24];
    b_matrix_at_grads(&grads, &mut b);
    Ok(stress_from_b(&b, d_mat, u_elem, 24))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{
        DirichletBc, IsotropicMaterial, NodalLoad, SparsePreconditioner, StaticSolverConfig,
        solve_tet_static, solve_tet_static_with_config,
    };
    use crate::mesher::{ElementOrder, generate_tet_mesh_from_box};

    #[test]
    fn sparse_preconditioners_match_cantilever_deflection() -> Result<(), Box<dyn std::error::Error>>
    {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // Slender cantilever beam: L = 100 mm, b = 10 mm, h = 10 mm, F = -100 N at x = L.
        let length = 100.0;
        let width = 10.0;
        let height = 10.0;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            8,
            2,
            2,
            ElementOrder::Tet10Straight,
        )?;
        let mat = IsotropicMaterial::steel();

        let fixed_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let tip_nodes: Vec<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| ((p[0] - length).abs() < 1e-6).then_some(i))
            .collect();
        let bcs = vec![DirichletBc {
            nodes: fixed_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        }];
        let total_load = -100.0;
        let per_node = total_load / (tip_nodes.len() as f64);
        let loads: Vec<NodalLoad> = tip_nodes
            .iter()
            .map(|&node| NodalLoad {
                node,
                force_n: [0.0, 0.0, per_node],
            })
            .collect();

        let baseline =
            solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &loads, &[], &client, DType::F64)?;
        let tip_deflection = |disps: &[[f64; 3]]| -> f64 {
            tip_nodes.iter().map(|&n| disps[n][2]).sum::<f64>() / (tip_nodes.len() as f64)
        };
        let base_w = tip_deflection(&baseline.displacements_mm);

        // Euler-Bernoulli analytical tip deflection delta = F * L^3 / (3 * E * I).
        let i_yy = width * height.powi(3) / 12.0;
        let euler_w = total_load * length.powi(3) / (3.0 * mat.youngs_modulus_mpa * i_yy);
        assert!(
            ((base_w - euler_w) / euler_w).abs() < 0.05,
            "baseline cantilever deflection {base_w} should match analytical {euler_w}"
        );

        for precond in [
            SparsePreconditioner::Jacobi,
            SparsePreconditioner::Chebyshev,
            SparsePreconditioner::Amg,
        ] {
            let cfg = StaticSolverConfig {
                preconditioner: precond,
                tolerance: 1e-9,
                max_iterations: 6_000,
            };
            let res = solve_tet_static_with_config::<CpuRuntime>(
                &mesh,
                &mat,
                &bcs,
                &loads,
                &[],
                &cfg,
                &client,
                DType::F64,
            )?;
            let w = tip_deflection(&res.displacements_mm);
            let rel_diff = ((w - base_w) / base_w).abs();
            assert!(
                rel_diff < 1e-4,
                "preconditioner {precond:?} differed from baseline by {rel_diff:.3e} (w={w}, base={base_w})"
            );
        }
        Ok(())
    }
}
