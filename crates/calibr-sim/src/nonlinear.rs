//! Nonlinear tetrahedral FEA on the `femr` kernel in Calibr units (`mm`, `MPa`, `N`): J2 von
//! Mises elastoplasticity with radial return and the consistent tangent, and frictionless
//! active-set penalty contact against rigid planes, both driven by incremental Newton-Raphson.

use femr::solver::SolveOptions;
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::fea::{
    DirichletBc, IsotropicMaterial, NodalLoad, SparsePreconditioner, SurfaceTraction,
};
use crate::femr_bridge::{self, FemrBoundary, sim_error};
use crate::mesher::TetMesh;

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
    /// Final free-DOF equilibrium residual norm in newtons recorded at each load step.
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
    ///
    /// Delegates to `femr` on the SI-converted plane, so [`SimError::InvalidParameter`] messages
    /// name `origin_m` and `penalty_stiffness_n_per_m` (meters, `N/m`), not the `*_mm` fields.
    pub fn validate_and_unit_normal(&self) -> Result<[f64; 3], SimError> {
        femr_bridge::femr_contact_plane(self)
            .unit_normal()
            .map_err(sim_error)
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
    /// Final free-DOF equilibrium residual Euclidean norm `||f_ext - K u - f_contact||_2` in
    /// newtons.
    pub equilibrium_residual: f64,
    /// Number of active-set Newton-Raphson passes executed (residual evaluations, including a
    /// converged final pass).
    pub iterations: usize,
    /// `true` when active set and equilibrium residual converged within `max_newton_iterations`.
    pub converged: bool,
}

/// Solves 3D J2 von Mises elastoplastic FEA on a `Tet4`/`Tet10` mesh with the `femr` kernel:
/// incremental load stepping, radial-return stress integration at every Gauss point, and
/// Newton-Raphson equilibrium iterations with the consistent elastoplastic tangent `C_ep`.
///
/// Loads and prescribed displacements scale with the load factor. Each step converges when the
/// free-DOF residual norm (N) is at most `tolerance * max(||lambda f_ext||, 1 N)`; a step that
/// exhausts `max_newton_iterations` is kept and clears [`ElastoPlasticResult::converged`].
/// Supports that leave a rigid-body mode free return [`SimError::Solver`].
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
    material.validate()?;
    config.validate()?;
    let input = FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, None, dtype)?;
    let j2 = femr_bridge::femr_j2(material)?;
    let sol = femr::solver::solve_tet_elastoplastic::<R>(
        client,
        &input.problem(&j2),
        &femr_bridge::newton_config(config, dtype),
        &SolveOptions::new(),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::elastoplastic_result(sol))
}

/// Solves frictionless penalty contact between an elastic `Tet4`/`Tet10` body and one or more
/// rigid [`ContactPlane`]s with the `femr` kernel, using single-step active-set Newton-Raphson.
///
/// A pass converges when the active set is unchanged from the previous pass and the free-DOF
/// residual norm (N) is at most `tolerance * max(||f_ext||, 1 N)`; `load_steps` does not apply.
/// Supports need not restrain rigid-body motion that the planes carry.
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
    config.validate()?;
    if contact_planes.is_empty() {
        return Err(SimError::InvalidParameter(
            "solve_tet_contact requires at least one ContactPlane".to_string(),
        ));
    }
    let input = FemrBoundary::convert::<R>(mesh, bcs, loads, tractions, None, dtype)?;
    let solid = femr_bridge::femr_material(material);
    let planes: Vec<_> = contact_planes
        .iter()
        .map(femr_bridge::femr_contact_plane)
        .collect();
    let sol = femr::solver::solve_tet_plane_contact::<R>(
        client,
        &input.problem(&solid),
        &planes,
        &femr_bridge::plane_contact_config(config, dtype),
        &SolveOptions::new(),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::contact_result(sol))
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
