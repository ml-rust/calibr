//! Coupled steady-state thermo-mechanical finite-element analysis on the `femr` kernel:
//! conduction with convective (Robin) boundaries, exact Gauss-point thermal eigenstrain loads,
//! and mechanical stress recovery `sigma = D (eps - eps_th)` in Calibr units (`mm`, `MPa`, `N`,
//! `degC`).

use femr::material::ThermoelasticMaterial;
use femr::solver::{SolveOptions, StaticLinearSolver, TetStaticConfig, TetThermalProblem};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::fea::{
    DirichletBc, FixedTemperatureBc, IsotropicMaterial, NodalLoad, StaticSolverConfig,
    SurfaceHeatFlux, SurfaceTraction,
};
use crate::femr_bridge::{self, FemrBoundary, material_error, sim_error};
use crate::mesher::TetMesh;

/// Thermal expansion specification for coupled thermo-mechanical FEA.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalMechanicalSpec {
    /// Isotropic linear coefficient of thermal expansion `alpha` in `1/K`.
    pub cte_per_k: f64,
    /// Stress-free reference temperature `T_ref` in degrees Celsius.
    pub ref_temp_c: f64,
}

impl ThermalMechanicalSpec {
    /// Checks finiteness of thermal expansion parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.cte_per_k.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "cte_per_k must be finite, got {}",
                self.cte_per_k
            )));
        }
        if !self.ref_temp_c.is_finite() {
            return Err(SimError::InvalidParameter(format!(
                "ref_temp_c must be finite, got {}",
                self.ref_temp_c
            )));
        }
        Ok(())
    }
}

/// Convective (Robin) surface heat transfer boundary condition `q_n = h (T_ambient - T)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvectionBc {
    /// Corner triangles `[n0, n1, n2]` on the convecting boundary (`Tet10` midsides resolved automatically).
    pub triangles: Vec<[usize; 3]>,
    /// Convective film coefficient `h` in `W/(m^2*K)` (`>= 0`).
    pub h_w_m2k: f64,
    /// Ambient fluid temperature `T_ambient` in degrees Celsius.
    pub t_ambient_c: f64,
}

/// Outputs of steady-state coupled thermo-mechanical FEA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoMechanicalResult {
    /// Nodal steady-state temperatures in degrees Celsius.
    pub temperatures_c: Vec<f64>,
    /// Minimum nodal temperature in degrees Celsius.
    pub min_temp_c: f64,
    /// Maximum nodal temperature in degrees Celsius.
    pub max_temp_c: f64,
    /// Nodal displacements `[ux, uy, uz]` in millimeters.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Representative element thermal eigenstrain `[eps_th, eps_th, eps_th, 0, 0, 0]`.
    pub element_thermal_strain: Vec<[f64; 6]>,
    /// Representative element mechanical Cauchy stress `sigma = D (eps - eps_th)` in MPa.
    pub element_mechanical_stress_mpa: Vec<[f64; 6]>,
    /// Representative element Von Mises mechanical stress in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Extrapolated and averaged nodal mechanical Cauchy stress in MPa.
    pub nodal_stress_mpa: Vec<[f64; 6]>,
    /// Maximum element Von Mises mechanical stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Global free-DOF structural equilibrium residual Euclidean norm `||K_ff u_f - rhs||_2` in
    /// newtons.
    pub equilibrium_residual: f64,
}

/// Solves weakly coupled steady-state thermo-mechanical FEA on a `Tet4` or `Tet10` mesh with the
/// `femr` kernel:
/// 1. Solves steady-state thermal conduction with prescribed temperatures (degrees Celsius), heat
///    fluxes (`W/m^2`), and optional convective (Robin) boundary conditions.
/// 2. Interpolates `T - T_ref` at element Gauss points and assembles the exact thermal
///    eigenstrain load vector `f_th = int B^T D alpha (T - T_ref) m dV`.
/// 3. Solves structural equilibrium `K u = f_mech + f_th` with the `femr` automatic linear solver
///    strategy (dense direct solve for small systems, otherwise preconditioned conjugate gradient;
///    the [`StaticSolverConfig`] preconditioner, tolerance, and iteration cap do not apply) and
///    recovers mechanical stress `sigma = D (eps - eps_th)` in MPa.
///
/// Displacements are in millimeters and forces in newtons. Supports that leave a rigid-body mode
/// free return [`SimError::Solver`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_thermomechanical<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    spec: &ThermalMechanicalSpec,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    convections: &[ConvectionBc],
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermoMechanicalResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    spec.validate()?;
    let input = FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, None, dtype)?;
    let solid = femr_bridge::femr_material(material);
    let thermoelastic =
        ThermoelasticMaterial::new(solid, spec.cte_per_k).map_err(material_error)?;

    let fixed = femr_bridge::femr_fixed_temperatures(fixed_temps);
    let fluxes = femr_bridge::femr_heat_fluxes(heat_fluxes);
    let films = femr_bridge::femr_convections(convections);
    let thermal_problem = TetThermalProblem::new(input.mesh(), &solid, &fixed)
        .with_heat_fluxes(&fluxes)
        .with_convections(&films);
    let options = SolveOptions::new();
    let thermal = femr::solver::solve_tet_thermal::<R>(client, &thermal_problem, dtype, &options)
        .map_err(sim_error)?;

    let sol = femr::solver::solve_tet_thermoelastic::<R>(
        client,
        &input.problem(&thermoelastic),
        &thermal.temperatures_k,
        femr_bridge::kelvin(spec.ref_temp_c),
        &TetStaticConfig {
            linear_solver: StaticLinearSolver::Auto,
            ..femr_bridge::femr_static_config(&StaticSolverConfig::default(), dtype)
        },
        &options,
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::thermomechanical_result(thermal, sol))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{ConvectionBc, ThermalMechanicalSpec, solve_tet_thermomechanical};
    use crate::fea::{DirichletBc, FixedTemperatureBc, IsotropicMaterial};
    use crate::mesher::{ElementOrder, generate_tet_mesh_from_box};

    #[test]
    fn thermomechanical_constrained_bar_matches_exact_thermal_stress_to_1e5()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let length = 100.0_f64;
        let width = 10.0_f64;
        let height = 10.0_f64;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            6,
            2,
            2,
            ElementOrder::Tet10Straight,
        )?;

        let mat = IsotropicMaterial::steel();
        let cte = 12e-6_f64;
        let ref_temp = 20.0_f64;
        let delta_t = 100.0_f64;
        let hot_temp = ref_temp + delta_t;
        let spec = ThermalMechanicalSpec {
            cte_per_k: cte,
            ref_temp_c: ref_temp,
        };

        let x0_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[0].abs() < 1e-6).then_some(i))
            .collect();
        let xl_nodes: BTreeSet<usize> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| ((p[0] - length).abs() < 1e-6).then_some(i))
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

        // Uniform heating Delta T = 100 K by fixing both ends at hot_temp (insulated lateral faces).
        let fixed_temps = vec![
            FixedTemperatureBc {
                nodes: x0_nodes.clone(),
                temperature_c: hot_temp,
            },
            FixedTemperatureBc {
                nodes: xl_nodes.clone(),
                temperature_c: hot_temp,
            },
        ];

        // 1. Axially constrained bar (ux = 0 at x=0 and x=L; lateral planes y=0, z=0 slide freely
        // to lock rigid-body modes without constraining lateral Poisson expansion).
        let constrained_bcs = vec![
            DirichletBc {
                nodes: x0_nodes.clone(),
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: xl_nodes.clone(),
                fix_xyz: [true, false, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: y0_nodes.clone(),
                fix_xyz: [false, true, false],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
            DirichletBc {
                nodes: z0_nodes.clone(),
                fix_xyz: [false, false, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            },
        ];

        let res_constrained = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &fixed_temps,
            &[],
            &[],
            &constrained_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;

        let exact_sigma_x = -mat.youngs_modulus_mpa * cte * delta_t;
        for (ei, s) in res_constrained
            .element_mechanical_stress_mpa
            .iter()
            .enumerate()
        {
            let rel_err = ((s[0] - exact_sigma_x) / exact_sigma_x).abs();
            assert!(
                rel_err < 1e-5,
                "element {ei} axial stress {:.6} MPa differed from exact {exact_sigma_x:.6} MPa (rel_err={rel_err:.3e})",
                s[0]
            );
            assert!(
                s[1].abs() < 1e-4 && s[2].abs() < 1e-4,
                "element {ei} lateral stresses ({:.3e}, {:.3e}) should vanish",
                s[1],
                s[2]
            );
        }

        // 2. Free bar (only x=0 fixed in X; free to expand axially and laterally).
        let free_bcs = vec![
            DirichletBc {
                nodes: x0_nodes.clone(),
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

        let res_free = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &fixed_temps,
            &[],
            &[],
            &free_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;

        let exact_dl = cte * delta_t * length;
        for &ni in &xl_nodes {
            let ux = res_free.displacements_mm[ni][0];
            let rel_err = ((ux - exact_dl) / exact_dl).abs();
            assert!(
                rel_err < 1e-5,
                "free end node {ni} expansion {ux:.8} mm differed from exact {exact_dl:.8} mm (rel_err={rel_err:.3e})"
            );
        }
        assert!(
            res_free.max_von_mises_mpa < 1e-4,
            "free thermal expansion must produce zero mechanical stress, got {:.3e} MPa",
            res_free.max_von_mises_mpa
        );

        // 3. Steady-state 1D conduction + Robin convection BC at x = L.
        let xl_tris: Vec<[usize; 3]> = mesh
            .boundary_triangles()
            .into_iter()
            .filter(|tri| {
                tri.iter()
                    .all(|&n| (mesh.nodes[n][0] - length).abs() < 1e-6)
            })
            .collect();
        let h_conv = 500.0_f64;
        let t_amb = 20.0_f64;
        let conv_res = solve_tet_thermomechanical::<CpuRuntime>(
            &mesh,
            &mat,
            &spec,
            &[FixedTemperatureBc {
                nodes: x0_nodes,
                temperature_c: hot_temp,
            }],
            &[],
            &[ConvectionBc {
                triangles: xl_tris,
                h_w_m2k: h_conv,
                t_ambient_c: t_amb,
            }],
            &free_bcs,
            &[],
            &[],
            &client,
            DType::F64,
        )?;
        let k_over_l = mat.thermal_conductivity_w_mk / (length * 1e-3);
        let exact_t_end = (k_over_l * hot_temp + h_conv * t_amb) / (k_over_l + h_conv);
        let avg_t_end = xl_nodes
            .iter()
            .map(|&n| conv_res.temperatures_c[n])
            .sum::<f64>()
            / (xl_nodes.len() as f64);
        assert!(
            ((avg_t_end - exact_t_end) / exact_t_end).abs() < 1e-5,
            "convection end temp {avg_t_end:.6} C differed from analytical {exact_t_end:.6} C"
        );

        Ok(())
    }
}
