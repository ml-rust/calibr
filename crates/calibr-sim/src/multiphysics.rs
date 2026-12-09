//! Multiphysics FEA extensions: node-to-surface multi-body contact with Coulomb friction and
//! two-step bolt preload with flange separation detection (augmented-Lagrangian loops on the
//! `femr` kernel), 3D Euler-Bernoulli beam and discrete Kirchhoff triangular (DKT) shell statics
//! on the `femr` frame and shell kernel, and incremental J2 von Mises elastoplasticity on the
//! `femr` Newton driver.

use std::collections::BTreeSet;

use femr::solver::SolveOptions;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{SimError, check_float_dtype};
use crate::fea::{DirichletBc, IsotropicMaterial, NodalLoad, StaticFeaResult, SurfaceTraction};
use crate::femr_bridge::{self, FemrBoundary, FemrFrame, sim_error};
use crate::mesher::TetMesh;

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
    /// Coulomb friction coefficient `mu >= 0` (`0.0` for frictionless contact). Ignored for bolt
    /// flange pairs, which are always frictionless.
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

/// Configuration of the augmented-Lagrangian contact loop shared by contact and bolt preload
/// solves.
///
/// Each outer iteration is one linear solve. The loop stops when no pair changed state, the
/// largest penetration of a closed pair is at most `gap_tol_mm`, and the largest normal or
/// tangential multiplier change is at most `force_tol * max(largest normal force, 1 N)`.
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
    /// Full structural displacement and stress fields. The reaction fields (`N`) are the support
    /// reactions of the last iteration with the contact forces included.
    pub static_result: StaticFeaResult,
    /// Per-pair contact forces, pressures, gaps, slips, and stick/slip status.
    pub pair_results: Vec<ContactPairResult>,
    /// Number of outer augmented-Lagrangian iterations executed.
    pub iterations: usize,
    /// Whether active-set and gap tolerances converged within `max_iterations`.
    pub converged: bool,
}

/// Solves a static multi-body contact problem with Coulomb friction using an
/// augmented-Lagrangian active-set iteration on the `femr` kernel.
///
/// Each pair ties `slave_node` to its projection on `master_face`; pairs with an initial gap of
/// at most `1e-6 mm` start closed. Closed pairs add `k_n` normal and, while sticking, `0.5 k_n`
/// tangential penalty stiffness. Supports need not restrain rigid-body motion that the contact
/// pairs carry. The nested static result reports the support reactions (`N`) on restrained DOFs
/// at the final iteration. Invalid inputs return [`SimError::InvalidParameter`] and a degenerate
/// mesh or master face returns [`SimError::MeshQuality`]; an unconverged loop still returns with
/// [`ContactStaticResult::converged`] cleared.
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
/// materials assigned per tetrahedral element (`materials[element_material_ids[e]]` on element
/// `e`). See [`solve_contact_static`] for the method, results, and errors.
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
    let input = FemrBoundary::convert::<R>(mesh, bcs, loads, tractions, None, dtype)?;
    let solids = femr_bridge::femr_materials(materials);
    let sol = femr::solver::solve_tet_pair_contact::<R>(
        client,
        &input.problem_with_materials(&solids, element_material_ids)?,
        &femr_bridge::femr_contact_pairs(contact_pairs, false),
        &femr_bridge::pair_contact_config(config, dtype),
        &SolveOptions::new(),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::contact_static_result(sol))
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
    /// Step 1 result (support reactions in `N`) after axial bolt pretension with zero external
    /// service load.
    pub preload_step: StaticFeaResult,
    /// Step 2 result (support reactions in `N`) with pretension closure locked under external
    /// service loads.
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

/// Rejects a bolt whose pretension force is not finite and strictly positive.
fn check_pretension(bolts: &[BoltPreloadSpec]) -> Result<(), SimError> {
    match bolts
        .iter()
        .enumerate()
        .find(|(_, b)| !b.pretension_force_n.is_finite() || b.pretension_force_n <= 0.0)
    {
        Some((bi, b)) => Err(SimError::InvalidParameter(format!(
            "bolt {bi} pretension_force_n must be finite and > 0, got {}",
            b.pretension_force_n
        ))),
        None => Ok(()),
    }
}

/// Solves a two-step bolted-joint FEA problem on the `femr` kernel: Step 1 applies axial bolt
/// pretension across split-section node pairs, and Step 2 locks the pretension closure under
/// external service loads, with optional frictionless flange contact pairs in both steps.
///
/// Step 1 pulls each split pair together with `F_p / n_pairs` (N) along the bolt axis, ties the
/// transverse pair motion with `lock_stiffness_n_per_mm`, and keeps the cut planar. The closure
/// `delta_p = (u_lower - u_upper) . axis` (mm) of every pair is then locked axially in Step 2,
/// and the final bolt force is `sum(F_p / n + k_lock ((u_upper - u_lower) . axis + delta_p))`.
/// The Coulomb coefficients of `flange_contact_pairs` are ignored. Both step results report the
/// support reactions (`N`) on restrained DOFs. Invalid inputs return
/// [`SimError::InvalidParameter`] and a degenerate mesh or master face returns
/// [`SimError::MeshQuality`].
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
/// tetrahedral element (`materials[element_material_ids[e]]` on element `e`). See
/// [`solve_bolt_preload_static`] for the method, results, and errors.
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
    check_pretension(bolts)?;
    let input =
        FemrBoundary::convert::<R>(mesh, bcs, service_loads, service_tractions, None, dtype)?;
    let solids = femr_bridge::femr_materials(materials);
    let sol = femr::solver::solve_tet_bolt_preload::<R>(
        client,
        &input.problem_with_materials(&solids, element_material_ids)?,
        &femr_bridge::femr_bolts(bolts),
        &femr_bridge::femr_contact_pairs(flange_contact_pairs, true),
        &femr_bridge::bolt_preload_config(contact_config, dtype),
        &SolveOptions::new(),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::bolt_preload_result(sol))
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
    /// Shear modulus `G` in MPa (`> 0`), independent of `E`.
    pub shear_modulus_mpa: f64,
    /// Cross-sectional area `A` in `mm^2` (`> 0`).
    pub area_mm2: f64,
    /// Second moment of area `I_y` about local `y` axis in `mm^4` (`> 0`).
    pub iy_mm4: f64,
    /// Second moment of area `I_z` about local `z` axis in `mm^4` (`> 0`).
    pub iz_mm4: f64,
    /// Torsional constant `J` in `mm^4` (`> 0`).
    pub j_mm4: f64,
    /// Reference up vector `r` orienting the cross-section: local `y = normalize(r x x)` and
    /// `z = x x y`. Global `Z` replaces it when it is zero or within `|cos| > 0.999` of the beam
    /// axis, and global `Y` when that axis is also within `|x_z| >= 0.9` of vertical.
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
    /// Normal pressure in MPa acting along the positive normal `normalize((p1 - p0) x (p2 - p0))`
    /// of the shell's corner coordinates.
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
    /// Global free-DOF equilibrium residual norm `||K_ff u_f - rhs||_2`, evaluated in SI units
    /// (force rows in `N`, moment rows in `N*m`).
    pub equilibrium_residual: f64,
}

/// Solves a static 6-DOF model of 3D Euler-Bernoulli beams and/or DKT triangular shells on the
/// `femr` frame and shell kernel.
///
/// Inputs are in `mm`, `MPa`, `N`, and `N*mm`; prescribed rotations and returned rotations are in
/// radians. `femr` solves directly when the model has at most 600 nodal DOFs (`6 * nodes.len()`)
/// and with IC(0)-preconditioned conjugate gradients above that. Nodes that no element connects
/// keep zero displacement.
///
/// # Errors
///
/// [`SimError::UnsupportedDType`] for a `dtype` the runtime cannot compute;
/// [`SimError::InvalidParameter`] for an empty model, out-of-range indices, non-finite loads or
/// prescribed values, invalid section or material properties, or a non-finite solution;
/// [`SimError::MeshQuality`] for zero-length beams, degenerate shells, or duplicate element
/// nodes; [`SimError::Solver`] when the linear solve fails.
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
    let frame = FemrFrame::convert(nodes, beams, shells, bcs, loads, shell_pressures)?;
    let sol = femr::solver::solve_static_with_prescribed::<R>(
        client,
        frame.model(),
        frame.load_case(),
        Some(frame.prescribed()),
        &femr_bridge::frame_solver_config(dtype),
    )
    .map_err(sim_error)?;
    femr_bridge::beam_shell_result(&sol, nodes.len())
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
    /// Residual evaluations in this load step, including the converged final one.
    pub nr_iterations: usize,
    /// Final free-DOF residual norm in Newtons.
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

/// Validates the load-step count, iteration cap, and residual tolerance.
fn check_elastoplastic_config(config: &ElastoplasticConfig) -> Result<(), SimError> {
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
    Ok(())
}

/// Solves a quasi-static 3D `Tet4`/`Tet10` elastoplastic FEA problem with J2 von Mises
/// bilinear isotropic hardening on the `femr` kernel: incremental load stepping, radial-return
/// stress integration at every Gauss point, and Newton-Raphson equilibrium iterations with the
/// consistent tangent.
///
/// Loads and prescribed displacements scale with the load factor. Each step converges when the
/// free-DOF residual norm (N) is at most `tol * max(||lambda f_ext||, 1 N)`; a step that exhausts
/// `max_nr_iterations` is kept and clears [`ElastoplasticFeaResult::converged`]. Element von
/// Mises stress and plastic strain are Gauss-point maxima, element Cauchy stress is the
/// Gauss-point mean. Supports that leave a rigid-body mode free return [`SimError::Solver`].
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
    material.validate()?;
    check_elastoplastic_config(config)?;
    let input = FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, None, dtype)?;
    let j2 = femr_bridge::femr_j2_bilinear(material)?;
    let sol = femr::solver::solve_tet_elastoplastic::<R>(
        client,
        &input.problem(&j2),
        &femr_bridge::elastoplastic_newton_config(config, dtype),
        &SolveOptions::new(),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::elastoplastic_fea_result(sol))
}
