//! Orthotropic 3D-printed and composite finite-element analysis on the `femr` kernel: 3D Bond
//! stiffness rotation, positive-definiteness checks, Tsai-Wu failure evaluation, and Goodman /
//! S-N high-cycle fatigue safety factors in Calibr units (`mm`, `MPa`, `N`).

use femr::material::{goodman_safety_factor, rotation_about_y, rotation_about_z};
use femr::solver::{OrthotropicChecks, TetOrientations};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::fea::{DirichletBc, NodalLoad, StaticSolverConfig, SurfaceTraction};
use crate::femr_bridge::{
    self, FemrBoundary, MPA_TO_PA, PA_TO_MPA, femr_fatigue, femr_orthotropic, material_error,
    sim_error, stiffness_mpa, voigt_pa,
};
use crate::mesher::TetMesh;

/// 3D orthotropic linear-elastic material with build/fiber orientation `Q` and Tsai-Wu strengths
/// in engineering CAD units (`MPa`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicMaterial {
    /// Young's modulus along material axis 1 (`X`, e.g., primary raster direction) in MPa.
    pub ex_mpa: f64,
    /// Young's modulus along material axis 2 (`Y`, transverse in-plane) in MPa.
    pub ey_mpa: f64,
    /// Young's modulus along material axis 3 (`Z`, interlayer build direction) in MPa.
    pub ez_mpa: f64,
    /// Major Poisson's ratio `nu_12` (`-eps_2 / eps_1` under uniaxial stress along axis 1).
    pub nu_xy: f64,
    /// Major Poisson's ratio `nu_23` (`-eps_3 / eps_2` under uniaxial stress along axis 2).
    pub nu_yz: f64,
    /// Major Poisson's ratio `nu_13` (`-eps_3 / eps_1` under uniaxial stress along axis 1).
    pub nu_xz: f64,
    /// Shear modulus `G_12` in MPa.
    pub g_xy_mpa: f64,
    /// Shear modulus `G_23` in MPa.
    pub g_yz_mpa: f64,
    /// Shear modulus `G_13` in MPa.
    pub g_xz_mpa: f64,
    /// Right-handed 3x3 orthogonal rotation matrix `Q` mapping material-frame vectors to global
    /// coordinates (`v_global = Q * v_material`, so columns of `Q` are the material axes in global frame).
    pub orientation_q: [[f64; 3]; 3],
    /// Tensile strength along material axis 1 (`X_t > 0`) in MPa.
    pub xt_mpa: f64,
    /// Compressive strength magnitude along material axis 1 (`X_c > 0`) in MPa.
    pub xc_mpa: f64,
    /// Tensile strength along material axis 2 (`Y_t > 0`) in MPa.
    pub yt_mpa: f64,
    /// Compressive strength magnitude along material axis 2 (`Y_c > 0`) in MPa.
    pub yc_mpa: f64,
    /// Tensile strength along material axis 3 (`Z_t > 0`) in MPa.
    pub zt_mpa: f64,
    /// Compressive strength magnitude along material axis 3 (`Z_c > 0`) in MPa.
    pub zc_mpa: f64,
    /// In-plane shear strength `S_12 > 0` in MPa.
    pub sxy_mpa: f64,
    /// Interlaminar shear strength `S_23 > 0` in MPa.
    pub syz_mpa: f64,
    /// Interlaminar shear strength `S_13 > 0` in MPa.
    pub sxz_mpa: f64,
}

impl OrthotropicMaterial {
    /// Returns the 3x3 identity orientation matrix (material axes aligned with global axes).
    #[must_use]
    pub const fn identity_orientation() -> [[f64; 3]; 3] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    /// Constructs a right-handed 3x3 rotation matrix about the global Y axis by `angle_rad`.
    #[must_use]
    pub fn rotation_y(angle_rad: f64) -> [[f64; 3]; 3] {
        rotation_about_y(angle_rad)
    }

    /// Constructs a right-handed 3x3 rotation matrix about the global Z axis by `angle_rad`.
    #[must_use]
    pub fn rotation_z(angle_rad: f64) -> [[f64; 3]; 3] {
        rotation_about_z(angle_rad)
    }

    /// Checks positive moduli, thermodynamic positive-definiteness of the 6x6 compliance
    /// (Sylvester's criterion), that `orientation_q` is a proper rotation, and positivity of all
    /// Tsai-Wu strengths.
    ///
    /// Delegates to `femr` on the SI-converted material, so [`SimError::InvalidParameter`]
    /// messages name `femr` quantities in pascals (for example `xt_pa`), not the `*_mpa` fields.
    pub fn validate(&self) -> Result<(), SimError> {
        femr_orthotropic(self).map(|_| ())
    }

    /// Computes the symmetric 6x6 orthotropic stiffness matrix `D_mat` in material coordinates
    /// in MPa using Voigt order `[xx, yy, zz, xy, yz, xz]`.
    pub fn material_stiffness_6x6(&self) -> Result<[[f64; 6]; 6], SimError> {
        Ok(stiffness_mpa(
            femr_orthotropic(self)?.material.stiffness_pa(),
        ))
    }

    /// Rotates the 6x6 orthotropic stiffness matrix into global coordinates (MPa) via the 3D Bond
    /// transformation `D_global = M_sigma(Q) * D_mat * M_sigma(Q)^T`.
    pub fn rotated_stiffness_6x6(&self) -> Result<[[f64; 6]; 6], SimError> {
        let ortho = femr_orthotropic(self)?;
        Ok(stiffness_mpa(
            &ortho.material.rotated_stiffness_pa(&ortho.orientation),
        ))
    }

    /// Evaluates the 3D Tsai-Wu interactive failure index `I_TW` for a stress tensor expressed in
    /// the material coordinate frame `[s11, s22, s33, s12, s23, s13]` in MPa. Failure is predicted
    /// when `I_TW >= 1.0`.
    pub fn tsai_wu_index(&self, stress_material_mpa: [f64; 6]) -> Result<f64, SimError> {
        let ortho = femr_orthotropic(self)?;
        ortho
            .strengths
            .index(&voigt_pa(stress_material_mpa))
            .map_err(material_error)
    }

    /// Rotates a global-frame Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in MPa into the
    /// material frame (`sigma_mat = Q^T * sigma_global * Q`) and evaluates
    /// [`Self::tsai_wu_index`].
    pub fn tsai_wu_index_global(&self, stress_global_mpa: [f64; 6]) -> Result<f64, SimError> {
        let ortho = femr_orthotropic(self)?;
        let stress_material_pa = ortho
            .orientation
            .stress_to_material(&voigt_pa(stress_global_mpa));
        ortho
            .strengths
            .index(&stress_material_pa)
            .map_err(material_error)
    }
}

/// High-cycle Basquin S-N and modified Goodman fatigue specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FatigueSpec {
    /// Ultimate tensile strength `S_ut` in MPa (`> 0`).
    pub ultimate_tensile_mpa: f64,
    /// Fully reversed endurance limit `S_e` in MPa at `endurance_cycles` (`> 0`).
    pub endurance_limit_mpa: f64,
    /// Basquin finite-life slope exponent `b` (`< 0`, typically `-0.05` to `-0.12`).
    pub basquin_exponent: f64,
    /// Knee cycle count `N_e` at which the endurance limit begins (`> 0`, typically `1e6`).
    pub endurance_cycles: f64,
    /// Target design cycle count `N` (`> 0`).
    pub target_cycles: f64,
    /// Cyclic load stress ratio `R = sigma_min / sigma_max` (e.g. `-1.0` fully reversed, `0.0` pulsating).
    pub stress_ratio_r: f64,
}

impl FatigueSpec {
    /// Checks physical validity of the S-N and Goodman fatigue parameters.
    ///
    /// Delegates to `femr` on the SI-converted spec, so [`SimError::InvalidParameter`] messages
    /// name `femr` quantities in pascals (for example `endurance_limit_pa`), not the `*_mpa` fields.
    pub fn validate(&self) -> Result<(), SimError> {
        femr_fatigue(self).validate().map_err(material_error)
    }

    /// Evaluates the S-N fatigue strength `S_f(N)` in MPa at `cycles` using the Basquin law
    /// capped at `ultimate_tensile_mpa` and floored at `endurance_limit_mpa` for `N >= N_e`.
    pub fn fatigue_strength_at_cycles(&self, cycles: f64) -> Result<f64, SimError> {
        let sf_pa = femr_fatigue(self)
            .fatigue_strength_pa(cycles)
            .map_err(material_error)?;
        Ok(sf_pa * PA_TO_MPA)
    }
}

/// Computes the modified Goodman high-cycle fatigue safety factor
/// `n_f = 1 / (sigma_a / S_f(N) + max(sigma_m, 0) / S_ut)` for alternating stress `sigma_a_mpa`
/// (`>= 0`, MPa) and mean stress `sigma_m_mpa` (MPa). Returns `f64::INFINITY` when both damage
/// terms vanish.
pub fn compute_goodman_safety_factor(
    sigma_a_mpa: f64,
    sigma_m_mpa: f64,
    spec: &FatigueSpec,
) -> Result<f64, SimError> {
    goodman_safety_factor(
        sigma_a_mpa * MPA_TO_PA,
        sigma_m_mpa * MPA_TO_PA,
        &femr_fatigue(spec),
    )
    .map_err(material_error)
}

/// Static orthotropic FEA results including per-element Tsai-Wu failure index and optional
/// high-cycle Goodman/S-N fatigue safety factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrthotropicFeaResult {
    /// Nodal displacements `[ux, uy, uz]` in millimeters for every node.
    pub displacements_mm: Vec<[f64; 3]>,
    /// Representative Von Mises equivalent stress per element in MPa.
    pub element_von_mises_mpa: Vec<f64>,
    /// Representative Tsai-Wu failure index per element (max over Gauss points for `Tet10`).
    pub element_tsai_wu_index: Vec<f64>,
    /// Optional per-element Goodman / S-N fatigue safety factor when [`FatigueSpec`] is provided.
    pub element_fatigue_safety_factor: Option<Vec<f64>>,
    /// Extrapolated and averaged nodal Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` in MPa.
    pub nodal_stress_mpa: Vec<[f64; 6]>,
    /// Maximum Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Maximum element Von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Maximum Tsai-Wu failure index across all elements (`>= 1.0` predicts failure).
    pub max_tsai_wu_index: f64,
    /// Minimum Goodman fatigue safety factor across all elements when fatigue evaluation is enabled.
    pub min_fatigue_safety_factor: Option<f64>,
    /// Global free-DOF equilibrium residual Euclidean norm `||K_ff u_f - rhs||_2` in newtons.
    pub equilibrium_residual: f64,
}

/// Solves 3D linear static orthotropic elasticity on a `Tet4` or `Tet10` mesh with the `femr`
/// kernel, with the material stiffness rotated by the Bond transformation of
/// [`OrthotropicMaterial::rotated_stiffness_6x6`] and `numr` preconditioned conjugate gradient
/// configured by [`StaticSolverConfig`], then evaluates per-element Tsai-Wu failure indices and
/// optional Goodman / S-N fatigue safety factors from the element von Mises stress as the cycle
/// peak.
///
/// Coordinates and displacements are in millimeters, tractions and stresses in MPa, forces in
/// newtons. Supports that leave a rigid-body mode free return [`SimError::Solver`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_orthotropic_static<R>(
    mesh: &TetMesh,
    material: &OrthotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    fatigue: Option<&FatigueSpec>,
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<OrthotropicFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let cancel = config.cancel.as_deref();
    let input = FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, cancel, dtype)?;
    let ortho = femr_orthotropic(material)?;
    let fatigue_pa = fatigue.map(femr_fatigue);
    let checks = OrthotropicChecks {
        tsai_wu: Some(&ortho.strengths),
        fatigue: fatigue_pa.as_ref(),
    };
    let sol = femr::solver::solve_tet_orthotropic_static::<R>(
        client,
        &input.problem(&ortho.material),
        TetOrientations::Uniform(&ortho.orientation),
        &checks,
        &femr_bridge::femr_static_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::orthotropic_result(sol))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::f64::consts::FRAC_PI_2;

    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{
        FatigueSpec, OrthotropicMaterial, compute_goodman_safety_factor,
        solve_tet_orthotropic_static,
    };
    use crate::fea::{DirichletBc, NodalLoad, StaticSolverConfig};
    use crate::mesher::{ElementOrder, generate_tet_mesh_from_box};

    #[test]
    fn orthotropic_3d_printed_cantilever_0_deg_vs_90_deg_and_tsai_wu()
    -> Result<(), Box<dyn std::error::Error>> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // FDM/FFF 3D-printed polymer: strong in XY raster plane, half stiffness & weaker in Z build direction.
        let e_xy = 3_200.0_f64;
        let e_z = 1_600.0_f64;
        let mat_0_deg = OrthotropicMaterial {
            ex_mpa: e_xy,
            ey_mpa: e_xy,
            ez_mpa: e_z,
            nu_xy: 0.32,
            nu_yz: 0.30,
            nu_xz: 0.30,
            g_xy_mpa: 1_200.0,
            g_yz_mpa: 900.0,
            g_xz_mpa: 900.0,
            orientation_q: OrthotropicMaterial::identity_orientation(),
            xt_mpa: 60.0,
            xc_mpa: 80.0,
            yt_mpa: 55.0,
            yc_mpa: 75.0,
            zt_mpa: 25.0,
            zc_mpa: 50.0,
            sxy_mpa: 35.0,
            syz_mpa: 20.0,
            sxz_mpa: 20.0,
        };

        // 90-degree Z-build orientation: rotate about Y by +pi/2 so weak material Z aligns with global X.
        let mat_90_deg = OrthotropicMaterial {
            orientation_q: OrthotropicMaterial::rotation_y(FRAC_PI_2),
            ..mat_0_deg
        };

        // Verify analytical Tsai-Wu boundary values = 1.0 at exact strengths.
        assert!((mat_0_deg.tsai_wu_index([60.0, 0.0, 0.0, 0.0, 0.0, 0.0])? - 1.0).abs() < 1e-12);
        assert!((mat_0_deg.tsai_wu_index([-80.0, 0.0, 0.0, 0.0, 0.0, 0.0])? - 1.0).abs() < 1e-12);
        assert!((mat_0_deg.tsai_wu_index([0.0, 0.0, 25.0, 0.0, 0.0, 0.0])? - 1.0).abs() < 1e-12);
        assert!((mat_0_deg.tsai_wu_index([0.0, 0.0, 0.0, 35.0, 0.0, 0.0])? - 1.0).abs() < 1e-12);

        // Verify Goodman S-N safety factor directly.
        let fatigue = FatigueSpec {
            ultimate_tensile_mpa: 60.0,
            endurance_limit_mpa: 22.0,
            basquin_exponent: -0.08,
            endurance_cycles: 1e6,
            target_cycles: 1e6,
            stress_ratio_r: 0.0,
        };
        let sf_check = compute_goodman_safety_factor(11.0, 11.0, &fatigue)?;
        let expected_sf = (11.0 / 22.0 + 11.0 / 60.0_f64).recip();
        assert!((sf_check - expected_sf).abs() < 1e-12);

        // Slender cantilever beam: L = 120 mm, b = 8 mm, h = 8 mm (aspect ratio 15 -> pure bending).
        let length = 120.0;
        let width = 8.0;
        let height = 8.0;
        let mesh = generate_tet_mesh_from_box(
            [0.0, 0.0, 0.0],
            [length, width, height],
            10,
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
        let total_load = -5.0_f64;
        let per_node = total_load / (tip_nodes.len() as f64);
        let loads: Vec<NodalLoad> = tip_nodes
            .iter()
            .map(|&node| NodalLoad {
                node,
                force_n: [0.0, 0.0, per_node],
            })
            .collect();

        let cfg = StaticSolverConfig::default();
        let res_0 = solve_tet_orthotropic_static::<CpuRuntime>(
            &mesh,
            &mat_0_deg,
            &bcs,
            &loads,
            &[],
            Some(&fatigue),
            &cfg,
            &client,
            DType::F64,
        )?;
        let res_90 = solve_tet_orthotropic_static::<CpuRuntime>(
            &mesh,
            &mat_90_deg,
            &bcs,
            &loads,
            &[],
            Some(&fatigue),
            &cfg,
            &client,
            DType::F64,
        )?;

        let tip_w = |disps: &[[f64; 3]]| -> f64 {
            tip_nodes.iter().map(|&n| disps[n][2]).sum::<f64>() / (tip_nodes.len() as f64)
        };
        let w_0 = tip_w(&res_0.displacements_mm).abs();
        let w_90 = tip_w(&res_90.displacements_mm).abs();
        let expected_ratio = e_xy / e_z;
        let actual_ratio = w_90 / w_0;
        let rel_err = ((actual_ratio - expected_ratio) / expected_ratio).abs();
        assert!(
            rel_err < 0.01,
            "90-deg vs 0-deg deflection ratio {actual_ratio:.6} must match E_xy/E_z={expected_ratio:.6} within 1% (rel_err={rel_err:.4e})"
        );

        // Under identical bending moment, 90-deg interlayer Z-axis carries the axial bending stress
        // (zt=25 vs xt=60), so its peak Tsai-Wu failure index must exceed 0-deg by > 2.5x.
        assert!(
            res_90.max_tsai_wu_index > 2.5 * res_0.max_tsai_wu_index,
            "expected 90-deg Tsai-Wu ({:.4}) > 2.5 * 0-deg Tsai-Wu ({:.4})",
            res_90.max_tsai_wu_index,
            res_0.max_tsai_wu_index
        );

        // Verify fatigue safety factors were populated and finite.
        let min_sf_0 = res_0
            .min_fatigue_safety_factor
            .ok_or("missing fatigue safety factor")?;
        assert!(min_sf_0.is_finite() && min_sf_0 > 0.0);

        Ok(())
    }
}
