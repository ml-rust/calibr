//! Body-fitted Tet4/Tet10 structural, modal, thermal, buckling, SIMP topology, and `femr` Hex8 FEA solvers.
//!
//! Tet4/Tet10 static, modal, thermal, and buckling solves, stiffness assembly, and the torque,
//! bearing, and centrifugal load builders run on the `femr` kernel in SI units; this module keeps
//! Calibr's millimeter, megapascal, and newton interface.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr::core::{
    DofMask, Element as FemrElement, ElementId as FemrElementId, ElementKind, LoadCase, LoadCaseId,
    Material as FemrMaterial, MaterialId as FemrMaterialId, MaterialKind,
    NodalLoad as FemrNodalLoad, Node as FemrNode, NodeId as FemrNodeId, StructuralModel,
};
use femr::solver::{
    MassFormulation, SolveOptions, SolverConfig, TetMaterials, TetThermalProblem, solve_static,
    solve_static_with_prescribed,
};
use numr::algorithm::iterative::{IterativeSolvers, PreconditionerType};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, CsrMatrix, SimError, add3, check_cancelled, check_finite_slice, check_float_dtype,
    cross3, invert_jac_3x3_t, norm3, scale3, solve_spd_csr_numr,
    solve_spd_csr_with_preconditioner_cancellable, sub3,
};
use crate::femr_bridge::{self, FemrStructural, M_TO_MM, MM_TO_M, MPA_TO_PA, sim_error};
use crate::mesher::{
    ElementOrder, TetMesh, sorted_edge_key, tet_det4, tet_gauss4, tet10_eval_jacobian,
};

pub(crate) const W_MK_TO_W_MMK: f64 = 1e-3;
pub(crate) const W_M2_TO_W_MM2: f64 = 1e-6;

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
    /// Incomplete Cholesky factorization with zero fill-in (`IC(0)`).
    Ic0,
    /// Polynomial Chebyshev preconditioner using Gershgorin spectral bounds.
    Chebyshev,
    /// Algebraic multigrid (AMG) preconditioner.
    Amg,
}

impl SparsePreconditioner {
    pub(crate) const fn to_numr(self) -> PreconditionerType {
        match self {
            Self::Jacobi => PreconditionerType::Jacobi,
            Self::Ic0 => PreconditionerType::Ic0,
            Self::Chebyshev => PreconditionerType::Chebyshev,
            Self::Amg => PreconditionerType::Amg,
        }
    }
}

/// Configuration for [`solve_tet_static_with_config`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaticSolverConfig {
    /// Sparse preconditioner passed to `numr` conjugate gradient.
    pub preconditioner: SparsePreconditioner,
    /// Relative residual convergence tolerance (`> 0`).
    pub tolerance: f64,
    /// Maximum conjugate gradient iterations (`>= 1`).
    pub max_iterations: usize,
    /// Optional cancellation flag checked during assembly and iterative solves.
    #[serde(skip)]
    pub cancel: Option<Arc<AtomicBool>>,
}

impl PartialEq for StaticSolverConfig {
    fn eq(&self, other: &Self) -> bool {
        self.preconditioner == other.preconditioner
            && self.tolerance == other.tolerance
            && self.max_iterations == other.max_iterations
    }
}

impl Default for StaticSolverConfig {
    fn default() -> Self {
        Self {
            preconditioner: SparsePreconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 4_000,
            cancel: None,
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
    /// Global free-DOF equilibrium residual Euclidean norm `||K_ff u_f - (f_f - K_fc u_c)||_2` in
    /// Newtons (zero when every DOF is constrained).
    pub equilibrium_residual: f64,
    /// Exact nodal reaction forces `[Rx, Ry, Rz]` in Newtons (`[0, 0, 0]` on unconstrained nodes).
    #[serde(default)]
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Sum of nodal reaction forces across all constrained nodes in Newtons.
    #[serde(default)]
    pub total_reaction_n: [f64; 3],
    /// Sum of applied nodal and surface-traction loads across all nodes in Newtons.
    #[serde(default)]
    pub total_applied_load_n: [f64; 3],
    /// Global force-balance residual `||total_applied_load_n + total_reaction_n||_2` in Newtons.
    #[serde(default)]
    pub reaction_balance_residual_n: f64,
}

/// Global force, moment, and free-DOF residual equilibrium diagnostics for a static FEA solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionEquilibriumReport {
    /// Nodal reaction forces `[Rx, Ry, Rz]` in Newtons (`[0, 0, 0]` on unconstrained nodes).
    pub reaction_forces_n: Vec<[f64; 3]>,
    /// Net applied nodal and surface-traction force `[Fx, Fy, Fz]` in Newtons.
    pub net_applied_force_n: [f64; 3],
    /// Net constrained-DOF reaction force `[Rx, Ry, Rz]` in Newtons.
    pub net_reaction_force_n: [f64; 3],
    /// Net applied moment `[Mx, My, Mz]` about `moment_origin_mm` in `N*mm`.
    pub net_applied_moment_nmm: [f64; 3],
    /// Net reaction moment `[MRx, MRy, MRz]` about `moment_origin_mm` in `N*mm`.
    pub net_reaction_moment_nmm: [f64; 3],
    /// Euclidean norm of force imbalance `||net_applied_force_n + net_reaction_force_n||_2` in Newtons.
    pub force_imbalance_n: f64,
    /// Euclidean norm of moment imbalance `||net_applied_moment_nmm + net_reaction_moment_nmm||_2` in `N*mm`.
    pub moment_imbalance_nmm: f64,
    /// Force imbalance normalized by nodal L1 force reference scale.
    pub relative_force_imbalance: f64,
    /// Moment imbalance normalized by nodal L1 moment reference scale.
    pub relative_moment_imbalance: f64,
    /// Euclidean norm of free-DOF equilibrium residual `||(K u - f)_free||_2` in Newtons.
    pub free_dof_residual_norm: f64,
}

/// Interpolated stress, displacement, and optional safety factor probed at a 3D point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StressProbeResult {
    /// Queried 3D point `[x, y, z]` in millimeters.
    pub point_mm: [f64; 3],
    /// Index of the containing (or nearest fallback) tetrahedral element.
    pub element_index: usize,
    /// Interpolated Von Mises equivalent stress at `point_mm` in MPa.
    pub von_mises_mpa: f64,
    /// Interpolated displacement vector `[ux, uy, uz]` at `point_mm` in millimeters.
    pub displacement_mm: [f64; 3],
    /// Euclidean magnitude of `displacement_mm` in millimeters.
    pub displacement_mag_mm: f64,
    /// Optional Factor of Safety (`yield_strength_mpa / von_mises_mpa`, clamped to `99.9`).
    pub factor_of_safety: Option<f64>,
}

/// Configuration for h-adaptive mesh convergence studies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HAdaptiveConfig {
    /// Starting target element edge length in millimeters (`> 0`).
    pub initial_edge_mm: f64,
    /// Maximum number of refinement passes (`>= 2`).
    pub max_passes: usize,
    /// Multiplicative edge-length reduction factor per pass in `(0, 1)`.
    pub refinement_ratio: f64,
    /// Target relative change in peak Von Mises stress for convergence (`> 0`).
    pub target_rel_change: f64,
    /// Optional cancellation flag checked between refinement passes and during solves.
    #[serde(skip)]
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for HAdaptiveConfig {
    fn default() -> Self {
        Self {
            initial_edge_mm: 10.0,
            max_passes: 4,
            refinement_ratio: 0.7,
            target_rel_change: 0.02,
            cancel: None,
        }
    }
}

/// Metrics recorded for a single pass of an h-adaptive mesh convergence study.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HAdaptiveStep {
    /// Zero-based refinement pass index.
    pub pass: usize,
    /// Target element edge length in millimeters for this pass.
    pub edge_mm: f64,
    /// Total structural degrees of freedom (`3 * node_count`).
    pub dof_count: usize,
    /// Total tetrahedral element count.
    pub element_count: usize,
    /// Maximum element Von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Relative change in peak Von Mises stress from the previous pass (`None` on pass `0`).
    pub rel_stress_change: Option<f64>,
}

/// Aggregate outputs of an h-adaptive mesh convergence study.
#[derive(Debug, Clone, PartialEq)]
pub struct HAdaptiveResult {
    /// Per-pass convergence history ordered from coarsest to finest mesh.
    pub steps: Vec<HAdaptiveStep>,
    /// `true` when `rel_stress_change <= target_rel_change` was reached within `max_passes`.
    pub converged: bool,
    /// `true` when peak stress increased monotonically without converging and jumped by `> 15%` on the final pass.
    pub possible_singularity: bool,
    /// Finest tetrahedral mesh solved in the final pass.
    pub final_mesh: TetMesh,
    /// Static FEA solution on `final_mesh`.
    pub final_result: StaticFeaResult,
}

/// Undamped natural vibration modal results sorted ascending by frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalFeaResult {
    /// Natural vibration frequencies `f_i = omega_i / (2 pi)` in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Mode shapes `[ux, uy, uz]` per node and mode, normalized to `phi^T M phi = 1` with
    /// displacements in millimeters and the mass matrix `M` in tonnes.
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

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh using `numr::Runtime`
/// with the default [`StaticSolverConfig`] (`SparsePreconditioner::Jacobi`).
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
    let config = StaticSolverConfig::default();
    solve_tet_static_with_config::<R>(
        mesh, material, bcs, loads, tractions, &config, client, dtype,
    )
}

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh with the `femr` kernel and
/// `numr` preconditioned conjugate gradient configured by [`StaticSolverConfig`].
///
/// Coordinates and displacements are in millimeters, tractions and stresses in MPa, forces in
/// newtons. Supports that leave a rigid-body mode free return [`SimError::Solver`].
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
    let input = FemrStructural::prepare::<R>(
        mesh,
        material,
        bcs,
        loads,
        tractions,
        config.cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_tet_static::<R>(
        client,
        &input.problem(),
        &femr_bridge::femr_static_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::static_result(sol))
}

/// Solves undamped structural natural frequencies (Hz) and mass-normalized mode shapes with the
/// `femr` kernel: dense Cholesky reduction for small systems and shift-invert sparse generalized
/// Lanczos (`numr::IterativeSolvers::sparse_eig_generalized_symmetric`) otherwise.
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
    solve_tet_modal_with_cancel::<R>(mesh, material, bcs, num_modes, None, client, dtype)
}

/// Solves undamped structural natural frequencies (Hz) and mass-normalized mode shapes with an
/// optional shared cancellation flag. The solver polls the flag at its checkpoints (matrix assembly
/// and eigensolver setup); once another thread sets it, the solve returns [`SimError::Cancelled`].
pub fn solve_tet_modal_with_cancel<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<ModalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let input =
        FemrStructural::prepare::<R>(mesh, material, bcs, &[], &[], cancel.as_deref(), dtype)?;
    let sol = femr::solver::solve_tet_modal::<R>(
        client,
        &input.problem(),
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::modal_result(sol))
}

/// Solves steady-state isotropic heat conduction `K_th T = Q` on a `Tet4` or `Tet10` mesh with
/// prescribed temperatures (degrees Celsius) and surface heat fluxes (`W/m^2`).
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
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_material = femr_bridge::femr_material(material);
    let fixed = femr_bridge::femr_fixed_temperatures(fixed_temps);
    let fluxes = femr_bridge::femr_heat_fluxes(heat_fluxes);
    let problem =
        TetThermalProblem::new(&femr_mesh, &femr_material, &fixed).with_heat_fluxes(&fluxes);
    let sol = femr::solver::solve_tet_thermal::<R>(client, &problem, dtype, &SolveOptions::new())
        .map_err(sim_error)?;
    Ok(femr_bridge::thermal_result(sol))
}

/// Solves linearized structural buckling `(K + lambda K_g) phi = 0` under reference loads with the
/// `femr` kernel: dense Cholesky reduction for small systems and shift-invert sparse generalized
/// Lanczos otherwise.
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
    solve_tet_buckling_with_cancel::<R>(
        mesh, material, bcs, loads, tractions, num_modes, None, client, dtype,
    )
}

/// Solves linearized structural buckling `(K + lambda K_g) phi = 0` with an optional shared
/// cancellation flag. The solver polls the flag at its checkpoints (assembly, pre-buckling static
/// solve, and shift estimation); once another thread sets it, the solve returns
/// [`SimError::Cancelled`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_buckling_with_cancel<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<BucklingFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let input = FemrStructural::prepare::<R>(
        mesh,
        material,
        bcs,
        loads,
        tractions,
        cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_tet_buckling::<R>(
        client,
        &input.problem(),
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(BucklingFeaResult {
        critical_load_factors: sol.load_factors,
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

        // Mesh-independent sensitivity filter.
        for (i, dst) in dc_filtered.iter_mut().enumerate() {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &(j, w) in &filter_weights[i] {
                num += w * rho[j] * dc[j];
                den += w;
            }
            *dst = num / (rho[i].max(1e-9) * den.max(1e-30));
        }

        // Optimality Criteria (OC) update via bisection on volume constraint Lagrange multiplier.
        let move_lim = 0.2_f64;
        let eta = 0.5_f64;
        let mut l1 = 0.0_f64;
        let mut l2 = 1e12_f64;
        rho_new.copy_from_slice(&rho);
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
            femr_bridge::point_m(p_mm),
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

    let mut total_applied_load_n = [0.0_f64; 3];
    for load in loads {
        total_applied_load_n = add3(total_applied_load_n, load.force_n);
    }

    Ok(StaticFeaResult {
        displacements_mm,
        element_von_mises_mpa,
        nodal_stress_mpa,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa,
        equilibrium_residual: sol.equilibrium_residual,
        reaction_forces_n: vec![[0.0; 3]; nodes_mm.len()],
        total_reaction_n: [0.0; 3],
        total_applied_load_n,
        reaction_balance_residual_n: 0.0,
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

/// Assembles the global 3D linear-elastic stiffness matrix (`N/mm`, DOF order
/// `[ux0, uy0, uz0, ux1, ...]`) in Compressed Sparse Row (CSR) format with the `femr` kernel.
pub fn assemble_tet_stiffness_csr(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
) -> Result<CsrMatrix, SimError> {
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_material = femr_bridge::femr_material(material);
    let k =
        femr::solver::assemble_tet_stiffness_csr(&femr_mesh, TetMaterials::Uniform(&femr_material))
            .map_err(sim_error)?;
    Ok(femr_bridge::csr_n_per_mm(k))
}

/// Assembles the global 3D linear-elastic stiffness matrix (`N/mm`) in CSR format with
/// per-element isotropic materials indexed by `element_material_ids`.
pub fn assemble_tet_stiffness_csr_multimaterial(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
) -> Result<CsrMatrix, SimError> {
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_materials: Vec<_> = materials.iter().map(femr_bridge::femr_material).collect();
    let k = femr::solver::assemble_tet_stiffness_csr(
        &femr_mesh,
        TetMaterials::PerElement {
            materials: &femr_materials,
            element_material: element_material_ids,
        },
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::csr_n_per_mm(k))
}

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

pub(crate) fn compute_reaction_equilibrium_from_stiffness(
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

pub(crate) fn build_global_to_free_map(n_dof: usize, free: &[usize]) -> Vec<Option<usize>> {
    let mut map = vec![None; n_dof];
    for (f_idx, &g_dof) in free.iter().enumerate() {
        map[g_dof] = Some(f_idx);
    }
    map
}

#[allow(clippy::too_many_arguments)]
fn solve_partitioned_with<F>(
    k_global: &CsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    cancel: Option<&AtomicBool>,
    solve_reduced: F,
) -> Result<(Vec<f64>, f64), SimError>
where
    F: FnOnce(&CsrMatrix, &[f64]) -> Result<Vec<f64>, SimError>,
{
    check_cancelled(cancel)?;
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

    let u_f = solve_reduced(&k_ff, &rhs)?;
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
    solve_partitioned_with(
        k_global,
        f_global,
        free,
        cons,
        u_c,
        n_dof,
        None,
        |k_ff, rhs| solve_spd_csr_numr::<R>(client, k_ff, rhs, dtype),
    )
}

/// Computes exact nodal reaction forces `r_c = K_cc u_c + K_cf u_f - f_c` on all constrained DOFs,
/// returning `(reaction_forces_n, total_reaction_n, total_applied_load_n, reaction_balance_residual_n)`.
pub(crate) fn recover_nodal_reactions(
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_partitioned_static_with_config<R>(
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
    let cancel = config.cancel.as_deref();
    solve_partitioned_with(
        k_global,
        f_global,
        free,
        cons,
        u_c,
        n_dof,
        cancel,
        |k_ff, rhs| {
            solve_spd_csr_with_preconditioner_cancellable::<R>(
                client,
                k_ff,
                rhs,
                config.preconditioner.to_numr(),
                config.tolerance,
                config.max_iterations,
                dtype,
                cancel,
            )
        },
    )
}

pub(crate) fn extract_displacements_mm(full_u: &[f64], n_nodes: usize) -> (Vec<[f64; 3]>, f64) {
    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }
    (displacements_mm, max_displacement_mm)
}

pub(crate) fn gather_tet10_coords(nodes: &[[f64; 3]], elem: &[usize]) -> [[f64; 3]; 10] {
    let mut coords = [[0.0_f64; 3]; 10];
    for (slot, &ni) in coords.iter_mut().zip(elem.iter()) {
        *slot = nodes[ni];
    }
    coords
}

pub(crate) fn gather_elem_u(elem: &[usize], full_u: &[f64], u_e: &mut [f64]) {
    for (a, &ni) in elem.iter().enumerate() {
        u_e[3 * a] = full_u[3 * ni];
        u_e[3 * a + 1] = full_u[3 * ni + 1];
        u_e[3 * a + 2] = full_u[3 * ni + 2];
    }
}

pub(crate) fn finalize_nodal_stress_average(
    nodal_sum: Vec<[f64; 6]>,
    nodal_cnt: Vec<usize>,
) -> Vec<[f64; 6]> {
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
    let mut db_stack = [0.0_f64; 6 * 30];
    let mut db_heap;
    let db: &mut [f64] = if edof <= 30 {
        &mut db_stack[..6 * edof]
    } else {
        db_heap = vec![0.0_f64; 6 * edof];
        &mut db_heap
    };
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

pub(crate) fn symmetrize_upper_to_lower(ke: &mut [f64], edof: usize) {
    for i in 0..edof {
        for j in (i + 1)..edof {
            ke[j * edof + i] = ke[i * edof + j];
        }
    }
}

fn tet_element_stiffness_into(
    mesh: &TetMesh,
    elem: &[usize],
    d_mat: &[[f64; 6]; 6],
    b_buf: &mut [f64],
    ke_buf: &mut [f64],
) -> Result<(usize, f64, [f64; 3]), SimError> {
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
            let b = &mut b_buf[..6 * edof];
            let ke = &mut ke_buf[..edof * edof];
            ke.fill(0.0);
            b_matrix_at_grads(&grads, b);
            add_bt_d_b(b, d_mat, vol, edof, ke);
            symmetrize_upper_to_lower(ke, edof);
            Ok((edof, vol, centroid))
        }
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            let coords = gather_tet10_coords(&mesh.nodes, elem);
            let edof = 30;
            let b = &mut b_buf[..6 * edof];
            let ke = &mut ke_buf[..edof * edof];
            ke.fill(0.0);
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
                b_matrix_at_grads(&grads, b);
                add_bt_d_b(b, d_mat, dv, edof, ke);
            }
            symmetrize_upper_to_lower(ke, edof);
            Ok((edof, vol, centroid))
        }
    }
}

fn tet_element_stiffness(
    mesh: &TetMesh,
    elem: &[usize],
    d_mat: &[[f64; 6]; 6],
) -> Result<(Vec<f64>, f64, [f64; 3]), SimError> {
    let edof = elem.len() * 3;
    let mut b = [0.0_f64; 6 * 30];
    let mut ke = vec![0.0_f64; edof * edof];
    let (_, vol, centroid) = tet_element_stiffness_into(mesh, elem, d_mat, &mut b, &mut ke)?;
    Ok((ke, vol, centroid))
}

pub(crate) fn validate_and_build_d_mats(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: Option<&[usize]>,
) -> Result<Vec<[[f64; 6]; 6]>, SimError> {
    if materials.is_empty() {
        return Err(SimError::InvalidParameter(
            "materials slice must be non-empty".to_string(),
        ));
    }
    if let Some(ids) = element_material_ids {
        if ids.len() != mesh.elements.len() {
            return Err(SimError::InvalidParameter(format!(
                "element_material_ids length ({}) must match element count ({})",
                ids.len(),
                mesh.elements.len()
            )));
        }
        for (ei, &mat_id) in ids.iter().enumerate() {
            if mat_id >= materials.len() {
                return Err(SimError::InvalidParameter(format!(
                    "element {ei} material index {mat_id} >= materials.len() ({})",
                    materials.len()
                )));
            }
        }
    }
    let mut d_mats = Vec::with_capacity(materials.len());
    for mat in materials {
        d_mats.push(mat.elasticity_matrix()?);
    }
    Ok(d_mats)
}

fn validate_multimaterial_d_mats(
    d_mats: &[[[f64; 6]; 6]],
    element_material_ids: Option<&[usize]>,
    n_elements: usize,
) -> Result<(), SimError> {
    if d_mats.is_empty() {
        return Err(SimError::InvalidParameter(
            "d_mats slice must be non-empty".to_string(),
        ));
    }
    if let Some(ids) = element_material_ids
        && ids.len() != n_elements
    {
        return Err(SimError::InvalidParameter(format!(
            "element_material_ids length ({}) must match element count ({n_elements})",
            ids.len(),
        )));
    }
    Ok(())
}

#[inline]
fn resolve_element_d_mat<'a>(
    d_mats: &'a [[[f64; 6]; 6]],
    element_material_ids: Option<&[usize]>,
    element_index: usize,
) -> Result<&'a [[f64; 6]; 6], SimError> {
    match element_material_ids {
        Some(ids) => d_mats.get(ids[element_index]).ok_or_else(|| {
            SimError::InvalidParameter(format!(
                "element {element_index} material index {} >= d_mats.len() ({})",
                ids[element_index],
                d_mats.len()
            ))
        }),
        None => Ok(&d_mats[0]),
    }
}

pub(crate) fn assemble_tet_stiffness(
    mesh: &TetMesh,
    d_mat: &[[f64; 6]; 6],
    scales: Option<&[f64]>,
) -> Result<CsrMatrix, SimError> {
    assemble_tet_stiffness_slice_cancellable(mesh, std::slice::from_ref(d_mat), None, scales, None)
}

pub(crate) fn assemble_tet_stiffness_slice_cancellable(
    mesh: &TetMesh,
    d_mats: &[[[f64; 6]; 6]],
    element_material_ids: Option<&[usize]>,
    scales: Option<&[f64]>,
    cancel: Option<&AtomicBool>,
) -> Result<CsrMatrix, SimError> {
    validate_multimaterial_d_mats(d_mats, element_material_ids, mesh.elements.len())?;
    if let Some(s) = scales
        && s.len() != mesh.elements.len()
    {
        return Err(SimError::InvalidParameter(format!(
            "stiffness scales length ({}) must match element count ({})",
            s.len(),
            mesh.elements.len()
        )));
    }

    let n_dof = mesh.nodes.len() * 3;
    let mut builder = CsrBuilder::new(n_dof, n_dof);
    let mut b_buf = [0.0_f64; 6 * 30];
    let mut ke_buf = [0.0_f64; 30 * 30];
    for (ei, elem) in mesh.elements.iter().enumerate() {
        if ei & 63 == 0 {
            check_cancelled(cancel)?;
        }
        let d_mat = resolve_element_d_mat(d_mats, element_material_ids, ei)?;
        let (edof, _, _) = tet_element_stiffness_into(mesh, elem, d_mat, &mut b_buf, &mut ke_buf)?;
        let scale = scales.map_or(1.0, |s| s[ei]);
        scatter_element_matrix_csr(elem, &ke_buf[..edof * edof], scale, 3, &mut builder);
    }
    check_cancelled(cancel)?;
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

pub(crate) fn scatter_element_matrix_csr(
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

pub(crate) fn assemble_thermal_fluxes(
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

pub(crate) fn strain_from_b(b: &[f64], u_e: &[f64], edof: usize) -> [f64; 6] {
    let mut eps = [0.0_f64; 6];
    for (r, eps_slot) in eps.iter_mut().enumerate() {
        let off = r * edof;
        let mut s = 0.0_f64;
        for (c, &u_val) in u_e.iter().enumerate().take(edof) {
            s += b[off + c] * u_val;
        }
        *eps_slot = s;
    }
    eps
}

pub(crate) fn stress_from_b(
    b: &[f64],
    d_mat: &[[f64; 6]; 6],
    u_e: &[f64],
    edof: usize,
) -> [f64; 6] {
    let eps = strain_from_b(b, u_e, edof);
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
    recover_tet_stresses_multimaterial(mesh, std::slice::from_ref(d_mat), None, full_u)
}

pub(crate) fn recover_tet_stresses_multimaterial(
    mesh: &TetMesh,
    d_mats: &[[[f64; 6]; 6]],
    element_material_ids: Option<&[usize]>,
    full_u: &[f64],
) -> Result<(Vec<f64>, Vec<[f64; 6]>), SimError> {
    validate_multimaterial_d_mats(d_mats, element_material_ids, mesh.elements.len())?;
    let n_nodes = mesh.nodes.len();
    if full_u.len() != n_nodes * 3 {
        return Err(SimError::InvalidParameter(format!(
            "displacement vector length ({}) must match 3 * node count ({})",
            full_u.len(),
            n_nodes * 3
        )));
    }
    let mut elem_vm = Vec::with_capacity(mesh.elements.len());
    let mut nodal_sum = vec![[0.0_f64; 6]; n_nodes];
    let mut nodal_cnt = vec![0usize; n_nodes];

    let s5 = 5.0_f64.sqrt();
    let extrap_diag = (1.0 + 3.0 * s5) / 4.0;
    let extrap_off = (1.0 - s5) / 4.0;
    let max_edof = mesh.elements.iter().map(|e| e.len() * 3).max().unwrap_or(0);
    let mut u_e = vec![0.0_f64; max_edof];
    let mut b = vec![0.0_f64; 6 * max_edof];

    for (ei, elem) in mesh.elements.iter().enumerate() {
        let d_mat = resolve_element_d_mat(d_mats, element_material_ids, ei)?;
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
                let coords = gather_tet10_coords(&mesh.nodes, elem);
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

pub(crate) fn min_max_slice(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

// =========================================================================
// Post-Processing, h-Adaptive Convergence, and SolidWorks-Style Load Helpers
// =========================================================================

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

/// Runs an h-adaptive mesh convergence study over `2..=config.max_passes` progressively refined
/// meshes (`edge_mm *= config.refinement_ratio`), stopping early when relative peak Von Mises
/// stress change falls within `config.target_rel_change` and flagging potential stress
/// singularities when peak stress increases monotonically by more than 15% on the final pass.
#[allow(clippy::too_many_arguments)]
pub fn solve_h_adaptive_static<R, FM, FB>(
    config: &HAdaptiveConfig,
    solver_config: &StaticSolverConfig,
    material: &IsotropicMaterial,
    mut build_mesh: FM,
    mut build_bcs_and_loads: FB,
    client: &R::Client,
    dtype: DType,
) -> Result<HAdaptiveResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
    FM: FnMut(f64) -> Result<TetMesh, SimError>,
    FB: FnMut(
        &TetMesh,
    ) -> Result<(Vec<DirichletBc>, Vec<NodalLoad>, Vec<SurfaceTraction>), SimError>,
{
    if !config.initial_edge_mm.is_finite() || config.initial_edge_mm <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig initial_edge_mm must be finite and > 0, got {}",
            config.initial_edge_mm
        )));
    }
    if config.max_passes < 2 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig max_passes must be >= 2, got {}",
            config.max_passes
        )));
    }
    if !config.refinement_ratio.is_finite()
        || config.refinement_ratio <= 0.0
        || config.refinement_ratio >= 1.0
    {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig refinement_ratio must lie in (0, 1), got {}",
            config.refinement_ratio
        )));
    }
    if !config.target_rel_change.is_finite() || config.target_rel_change <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig target_rel_change must be finite and > 0, got {}",
            config.target_rel_change
        )));
    }

    let cancel_arc = config
        .cancel
        .clone()
        .or_else(|| solver_config.cancel.clone());
    let cancel_ref = cancel_arc.as_deref();
    let pass_solver_cfg = StaticSolverConfig {
        preconditioner: solver_config.preconditioner,
        tolerance: solver_config.tolerance,
        max_iterations: solver_config.max_iterations,
        cancel: cancel_arc.clone(),
    };

    let mut steps = Vec::with_capacity(config.max_passes);
    let mut converged = false;
    let mut edge_mm = config.initial_edge_mm;
    let mut last_mesh: Option<TetMesh> = None;
    let mut last_result: Option<StaticFeaResult> = None;

    for pass in 0..config.max_passes {
        check_cancelled(cancel_ref)?;
        let mesh = build_mesh(edge_mm)?;
        check_cancelled(cancel_ref)?;
        let (bcs, loads, tractions) = build_bcs_and_loads(&mesh)?;
        check_cancelled(cancel_ref)?;

        let res = solve_tet_static_with_config::<R>(
            &mesh,
            material,
            &bcs,
            &loads,
            &tractions,
            &pass_solver_cfg,
            client,
            dtype,
        )?;

        let rel_stress_change = steps.last().map(|prev: &HAdaptiveStep| {
            let diff = (res.max_von_mises_mpa - prev.max_von_mises_mpa).abs();
            let denom = prev.max_von_mises_mpa.abs();
            if denom <= 1e-12 && diff <= 1e-12 {
                0.0
            } else {
                diff / denom.max(1e-12)
            }
        });

        steps.push(HAdaptiveStep {
            pass,
            edge_mm,
            dof_count: mesh.nodes.len() * 3,
            element_count: mesh.elements.len(),
            max_von_mises_mpa: res.max_von_mises_mpa,
            max_displacement_mm: res.max_displacement_mm,
            rel_stress_change,
        });

        last_mesh = Some(mesh);
        last_result = Some(res);

        if let Some(rel) = rel_stress_change
            && rel <= config.target_rel_change
        {
            converged = true;
            break;
        }

        edge_mm *= config.refinement_ratio;
    }

    let possible_singularity = if !converged && steps.len() >= 2 {
        let monotonic_increase = steps
            .windows(2)
            .all(|w| w[1].max_von_mises_mpa > w[0].max_von_mises_mpa);
        let prev = steps[steps.len() - 2].max_von_mises_mpa;
        let last = steps[steps.len() - 1].max_von_mises_mpa;
        let final_rel_increase = (last - prev) / prev.abs().max(1e-12);
        monotonic_increase && final_rel_increase > 0.15
    } else {
        false
    };

    let (Some(final_mesh), Some(final_result)) = (last_mesh, last_result) else {
        return Err(SimError::Solver(
            "h-adaptive loop completed without producing a solution".to_string(),
        ));
    };

    Ok(HAdaptiveResult {
        steps,
        converged,
        possible_singularity,
        final_mesh,
        final_result,
    })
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
    let mut b = [0.0_f64; 6 * 24];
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
    let mut b = [0.0_f64; 6 * 24];
    b_matrix_at_grads(&grads, &mut b);
    Ok(stress_from_b(&b, d_mat, u_elem, 24))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::f64::consts::PI;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{
        DirichletBc, HAdaptiveConfig, IsotropicMaterial, NodalLoad, SparsePreconditioner,
        StaticSolverConfig, SurfaceTraction, build_bearing_nodal_loads, build_torque_nodal_loads,
        compute_nodal_fos, probe_point_stress, solve_h_adaptive_static, solve_tet_buckling,
        solve_tet_static, solve_tet_static_with_config,
    };
    use crate::error::{SimError, add3, cross3, dot3, norm3, scale3, sub3};
    use crate::mesher::{ElementOrder, TetMesh, generate_tet_mesh_from_box};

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
            SparsePreconditioner::Ic0,
            SparsePreconditioner::Chebyshev,
            SparsePreconditioner::Amg,
        ] {
            let cfg = StaticSolverConfig {
                preconditioner: precond,
                tolerance: 1e-9,
                max_iterations: 6_000,
                cancel: None,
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

    #[test]
    fn cantilever_reaction_force_equilibrium() -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let length = 80.0;
        let width = 10.0;
        let height = 10.0;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            6,
            2,
            2,
            ElementOrder::Tet4,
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
            nodes: fixed_nodes.clone(),
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        }];
        let total_fx = 50.0;
        let total_fz = -250.0;
        let inv_n = (tip_nodes.len() as f64).recip();
        let loads: Vec<NodalLoad> = tip_nodes
            .iter()
            .map(|&node| NodalLoad {
                node,
                force_n: [total_fx * inv_n, 0.0, total_fz * inv_n],
            })
            .collect();

        let res =
            solve_tet_static::<CpuRuntime>(&mesh, &mat, &bcs, &loads, &[], &client, DType::F64)?;

        assert_eq!(res.reaction_forces_n.len(), mesh.nodes.len());
        assert!(
            res.reaction_balance_residual_n < 1e-6,
            "reaction balance residual {} >= 1e-6",
            res.reaction_balance_residual_n
        );
        assert!((res.total_applied_load_n[0] - total_fx).abs() < 1e-9);
        assert!(res.total_applied_load_n[1].abs() < 1e-9);
        assert!((res.total_applied_load_n[2] - total_fz).abs() < 1e-9);
        assert!((res.total_reaction_n[0] + total_fx).abs() < 1e-6);
        assert!(res.total_reaction_n[1].abs() < 1e-6);
        assert!((res.total_reaction_n[2] + total_fz).abs() < 1e-6);

        for (ni, &r) in res.reaction_forces_n.iter().enumerate() {
            if !fixed_nodes.contains(&ni) {
                assert_eq!(r, [0.0, 0.0, 0.0], "unconstrained node {ni} had reaction");
            }
        }
        Ok(())
    }

    #[test]
    fn torque_nodal_loads_exact_net_torque_and_zero_force() {
        let n_ring = 24usize;
        let radius = 15.0_f64;
        let mut nodes = Vec::with_capacity(n_ring);
        for i in 0..n_ring {
            let theta = 2.0 * PI * (i as f64) / (n_ring as f64);
            nodes.push([radius * theta.cos(), radius * theta.sin(), 5.0]);
        }
        let mesh = TetMesh {
            nodes,
            elements: Vec::new(),
            order: ElementOrder::Tet4,
            boundary_face_nodes: Default::default(),
            named_sets: Default::default(),
        };
        let node_indices: Vec<usize> = (0..n_ring).collect();
        let origin = [0.0, 0.0, 5.0];
        let axis = [0.0, 0.0, 1.0];
        let target_torque_nm = 42.5;

        let loads = build_torque_nodal_loads(&mesh, &node_indices, origin, axis, target_torque_nm);
        assert_eq!(loads.len(), n_ring);

        let mut net_force = [0.0_f64; 3];
        let mut net_torque_nmm = 0.0_f64;
        for load in &loads {
            net_force = add3(net_force, load.force_n);
            let r = sub3(mesh.nodes[load.node], origin);
            net_torque_nmm += dot3(cross3(r, load.force_n), axis);
        }
        let net_torque_nm = net_torque_nmm * 1e-3;
        assert!(
            (net_torque_nm - target_torque_nm).abs() < 1e-9,
            "net torque {net_torque_nm} != {target_torque_nm}"
        );
        assert!(
            norm3(net_force) < 1e-9,
            "net force {net_force:?} should be ~0"
        );
    }

    #[test]
    fn bearing_nodal_loads_exact_net_force_along_load_dir() {
        let n_ring = 36usize;
        let radius = 20.0_f64;
        let mut nodes = Vec::with_capacity(n_ring);
        for i in 0..n_ring {
            let theta = 2.0 * PI * (i as f64) / (n_ring as f64);
            nodes.push([radius * theta.cos(), radius * theta.sin(), 0.0]);
        }
        let mesh = TetMesh {
            nodes,
            elements: Vec::new(),
            order: ElementOrder::Tet4,
            boundary_face_nodes: Default::default(),
            named_sets: Default::default(),
        };
        let node_indices: Vec<usize> = (0..n_ring).collect();
        let origin = [0.0, 0.0, 0.0];
        let axis = [0.0, 0.0, 1.0];
        let load_dir = [1.0, 0.0, 0.0];
        let total_force_n = 1_250.0;

        let loads =
            build_bearing_nodal_loads(&mesh, &node_indices, origin, axis, load_dir, total_force_n);
        assert!(!loads.is_empty());
        assert!(
            loads.len() < n_ring,
            "only loaded half-cylinder should receive loads"
        );

        let mut net_force = [0.0_f64; 3];
        let dir_unit = scale3(load_dir, norm3(load_dir).recip());
        for load in &loads {
            net_force = add3(net_force, load.force_n);
            let p = mesh.nodes[load.node];
            assert!(
                dot3(p, dir_unit) > 0.0,
                "loaded node must lie on cos(theta) > 0 half"
            );
        }
        let along_dir = dot3(net_force, dir_unit);
        assert!(
            (along_dir - total_force_n).abs() < 1e-9,
            "net bearing force along load_dir {along_dir} != {total_force_n}"
        );
        assert!(
            net_force[1].abs() < 1e-9 && net_force[2].abs() < 1e-9,
            "symmetric bearing transverse net force should vanish, got {net_force:?}"
        );
    }

    #[test]
    fn probe_point_stress_recovers_exact_interior_field() -> Result<(), Box<dyn std::error::Error>>
    {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // Uniaxial tension block: L = 40 mm, cross-section 10x10 mm, sigma_xx = 100 MPa.
        let length = 40.0;
        let width = 10.0;
        let height = 10.0;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            4,
            2,
            2,
            ElementOrder::Tet4,
        )?;
        let mat = IsotropicMaterial::steel();
        let sigma_xx = 100.0;

        // Statically determinate roller supports allowing free Poisson contraction (nu = 0.3).
        let x0_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let y0_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[1].abs() < 1e-6).then_some(i))
            .collect();
        let z0_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[2].abs() < 1e-6).then_some(i))
            .collect();
        let bcs = vec![
            DirichletBc {
                nodes: x0_nodes,
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: y0_nodes,
                fix_xyz: [false, true, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: z0_nodes,
                fix_xyz: [false, false, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
        ];

        let x_max_tris: Vec<[usize; 3]> = mesh
            .boundary_triangles()
            .into_iter()
            .filter(|tri| {
                tri.iter()
                    .all(|&ni| (mesh.nodes[ni][0] - length).abs() < 1e-6)
            })
            .collect();
        let tractions = vec![SurfaceTraction {
            triangles: x_max_tris,
            traction_mpa: [sigma_xx, 0.0, 0.0],
        }];

        let res = solve_tet_static::<CpuRuntime>(
            &mesh,
            &mat,
            &bcs,
            &[],
            &tractions,
            &client,
            DType::F64,
        )?;

        let yield_mpa = 250.0;
        let query = [23.5, 4.2, 6.1];
        let probe = probe_point_stress(&mesh, &res, query, Some(yield_mpa))
            .ok_or("probe_point_stress returned None for interior point")?;

        let expected_ux = (sigma_xx / mat.youngs_modulus_mpa) * query[0];
        let expected_uy = -mat.poisson_ratio * (sigma_xx / mat.youngs_modulus_mpa) * query[1];
        let expected_uz = -mat.poisson_ratio * (sigma_xx / mat.youngs_modulus_mpa) * query[2];

        assert!(
            (probe.displacement_mm[0] - expected_ux).abs() < 1e-6,
            "ux={} vs expected {}",
            probe.displacement_mm[0],
            expected_ux
        );
        assert!(
            (probe.displacement_mm[1] - expected_uy).abs() < 1e-6,
            "uy={} vs expected {}",
            probe.displacement_mm[1],
            expected_uy
        );
        assert!(
            (probe.displacement_mm[2] - expected_uz).abs() < 1e-6,
            "uz={} vs expected {}",
            probe.displacement_mm[2],
            expected_uz
        );
        assert!(
            (probe.von_mises_mpa - sigma_xx).abs() < 1e-4,
            "von_mises={} vs expected {sigma_xx}",
            probe.von_mises_mpa
        );
        let expected_fos = yield_mpa / sigma_xx;
        let fos = probe.factor_of_safety.ok_or("expected Some(fos)")?;
        assert!((fos - expected_fos).abs() < 1e-4);

        let (nodal_fos, min_fos) = compute_nodal_fos(&res, yield_mpa);
        assert_eq!(nodal_fos.len(), mesh.nodes.len());
        assert!((min_fos - expected_fos).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn h_adaptive_static_converges_and_respects_cancellation()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let mat = IsotropicMaterial::steel();
        let dims = [20.0, 10.0, 10.0];

        let build_mesh = |edge_mm: f64| {
            let nx = (dims[0] / edge_mm).ceil().max(1.0) as usize;
            let ny = (dims[1] / edge_mm).ceil().max(1.0) as usize;
            let nz = (dims[2] / edge_mm).ceil().max(1.0) as usize;
            generate_tet_mesh_from_box([0.0, 0.0, 0.0], dims, nx, ny, nz, ElementOrder::Tet4)
        };
        let build_bcs_and_loads = |mesh: &TetMesh| {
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
            let z0: BTreeSet<usize> = mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (p[2].abs() < 1e-6).then_some(i))
                .collect();
            let bcs = vec![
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
                DirichletBc {
                    nodes: z0,
                    fix_xyz: [false, false, true],
                    prescribed_mm: [0.0, 0.0, 0.0],
                },
            ];
            let x_max_tris: Vec<[usize; 3]> = mesh
                .boundary_triangles()
                .into_iter()
                .filter(|tri| {
                    tri.iter()
                        .all(|&ni| (mesh.nodes[ni][0] - dims[0]).abs() < 1e-6)
                })
                .collect();
            let tractions = vec![SurfaceTraction {
                triangles: x_max_tris,
                traction_mpa: [50.0, 0.0, 0.0],
            }];
            Ok((bcs, Vec::new(), tractions))
        };

        let cfg = HAdaptiveConfig {
            initial_edge_mm: 10.0,
            max_passes: 3,
            refinement_ratio: 0.6,
            target_rel_change: 0.01,
            cancel: None,
        };
        let solver_cfg = StaticSolverConfig::default();

        let out = solve_h_adaptive_static::<CpuRuntime, _, _>(
            &cfg,
            &solver_cfg,
            &mat,
            build_mesh,
            build_bcs_and_loads,
            &client,
            DType::F64,
        )?;
        assert!(out.converged, "uniform tension block should converge");
        assert!(!out.possible_singularity);
        assert_eq!(out.steps.len(), 2);
        assert!((out.final_result.max_von_mises_mpa - 50.0).abs() < 1e-3);

        // Verify AtomicBool cancellation returns SimError::Cancelled immediately.
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let cancelled_cfg = HAdaptiveConfig {
            cancel: Some(cancel_flag),
            ..cfg
        };
        let err = solve_h_adaptive_static::<CpuRuntime, _, _>(
            &cancelled_cfg,
            &solver_cfg,
            &mat,
            build_mesh,
            build_bcs_and_loads,
            &client,
            DType::F64,
        );
        assert!(
            matches!(err, Err(SimError::Cancelled)),
            "expected Err(SimError::Cancelled), got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn euler_column_buckling_matches_euler_bernoulli_trend()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let mat = IsotropicMaterial::steel();
        let b = 10.0;
        let h = 10.0;
        let ref_load_n = 1_000.0;

        let solve_blf = |length: f64| -> Result<f64, Box<dyn std::error::Error>> {
            let mesh = generate_tet_mesh_from_box(
                [0.0, 0.0, 0.0],
                [length, b, h],
                8,
                2,
                2,
                ElementOrder::Tet10Straight,
            )?;
            let fixed_nodes: BTreeSet<usize> = mesh
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
                .collect();
            let bcs = vec![DirichletBc {
                nodes: fixed_nodes,
                fix_xyz: [true, true, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            }];
            let x_max_tris: Vec<[usize; 3]> = mesh
                .boundary_triangles()
                .into_iter()
                .filter(|tri| {
                    tri.iter()
                        .all(|&ni| (mesh.nodes[ni][0] - length).abs() < 1e-6)
                })
                .collect();
            let sigma_comp = -ref_load_n / (b * h);
            let tractions = vec![SurfaceTraction {
                triangles: x_max_tris,
                traction_mpa: [sigma_comp, 0.0, 0.0],
            }];
            let buck = solve_tet_buckling::<CpuRuntime>(
                &mesh,
                &mat,
                &bcs,
                &[],
                &tractions,
                1,
                &client,
                DType::F64,
            )?;
            Ok(buck.critical_load_factors[0])
        };

        let l1 = 100.0;
        let l2 = 150.0;
        let blf1 = solve_blf(l1)?;
        let blf2 = solve_blf(l2)?;

        assert!(
            blf1.is_finite() && blf1 > 0.0,
            "BLF1 must be positive finite"
        );
        assert!(
            blf2.is_finite() && blf2 > 0.0,
            "BLF2 must be positive finite"
        );
        assert!(
            blf1 > blf2,
            "shorter column must have higher BLF: blf1={blf1}, blf2={blf2}"
        );

        // Fixed-free Euler critical load P_cr = pi^2 * E * I / (4 * L^2).
        let i_min = b * h.powi(3) / 12.0;
        let p_cr_1 = PI * PI * mat.youngs_modulus_mpa * i_min / (4.0 * l1 * l1);
        let p_cr_2 = PI * PI * mat.youngs_modulus_mpa * i_min / (4.0 * l2 * l2);
        let rel_err_1 = ((blf1 * ref_load_n - p_cr_1) / p_cr_1).abs();
        let rel_err_2 = ((blf2 * ref_load_n - p_cr_2) / p_cr_2).abs();
        assert!(
            rel_err_1 < 0.10 && rel_err_2 < 0.10,
            "buckling loads should match Euler-Bernoulli trend: rel_err_1={rel_err_1:.3}, rel_err_2={rel_err_2:.3}"
        );
        Ok(())
    }
}
