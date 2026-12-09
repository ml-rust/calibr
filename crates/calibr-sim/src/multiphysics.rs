//! Multiphysics FEA extensions: node-to-surface multi-body contact with Coulomb friction and
//! two-step bolt preload with flange separation detection (augmented-Lagrangian loops on the
//! `femr` kernel), 3D Euler-Bernoulli beam and discrete Kirchhoff triangular (DKT) shell
//! elements, and incremental J2 von Mises elastoplasticity on the `femr` Newton driver.

use std::collections::BTreeSet;

use femr::solver::SolveOptions;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{
    CsrBuilder, SimError, check_finite_slice, check_float_dtype, cross3, dot3, norm3, scale3, sub3,
};
use crate::fea::{
    DirichletBc, IsotropicMaterial, NodalLoad, StaticFeaResult, SurfaceTraction,
    solve_partitioned_static,
};
use crate::femr_bridge::{self, FemrBoundary, sim_error};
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
