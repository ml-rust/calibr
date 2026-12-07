//! Orthotropic 3D-printed and composite finite-element analysis with 3D Bond stiffness
//! rotation, Sylvester positive-definiteness checks, Tsai-Wu failure evaluation, and
//! Goodman / S-N high-cycle fatigue safety factors.

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use serde::{Deserialize, Serialize};

use crate::error::{SimError, check_float_dtype, norm3};
use crate::fea::{
    DirichletBc, NodalLoad, StaticSolverConfig, SurfaceTraction, assemble_structural_loads,
    assemble_tet_stiffness, b_matrix_at_grads, check_geometric_rigid_body_modes,
    collect_dirichlet_maps, finalize_nodal_stress_average, gather_elem_u,
    partition_structural_dofs, solve_partitioned_static_with_config, stress_from_b,
    tet4_linear_grads, validate_mesh_for_fea, von_mises_stress,
};
use crate::mesher::{ElementOrder, TetMesh, tet_gauss4, tet10_eval_jacobian};

/// Voigt component index mapping `(i, j)` for `[xx, yy, zz, xy, yz, xz]`.
const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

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
        let (s, c) = angle_rad.sin_cos();
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    }

    /// Constructs a right-handed 3x3 rotation matrix about the global Z axis by `angle_rad`.
    #[must_use]
    pub fn rotation_z(angle_rad: f64) -> [[f64; 3]; 3] {
        let (s, c) = angle_rad.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    }

    /// Checks thermodynamic positive-definiteness via Sylvester's criterion on the 6x6 compliance
    /// matrix, orthogonality of `orientation_q`, and positivity of all Tsai-Wu strengths.
    pub fn validate(&self) -> Result<(), SimError> {
        let moduli = [
            ("ex_mpa", self.ex_mpa),
            ("ey_mpa", self.ey_mpa),
            ("ez_mpa", self.ez_mpa),
            ("g_xy_mpa", self.g_xy_mpa),
            ("g_yz_mpa", self.g_yz_mpa),
            ("g_xz_mpa", self.g_xz_mpa),
        ];
        for (name, val) in moduli {
            if !val.is_finite() || val <= 0.0 {
                return Err(SimError::InvalidParameter(format!(
                    "orthotropic {name} must be finite and > 0, got {val}"
                )));
            }
        }

        let nus = [
            ("nu_xy", self.nu_xy),
            ("nu_yz", self.nu_yz),
            ("nu_xz", self.nu_xz),
        ];
        for (name, val) in nus {
            if !val.is_finite() {
                return Err(SimError::InvalidParameter(format!(
                    "orthotropic {name} must be finite, got {val}"
                )));
            }
        }

        // Reciprocal minor Poisson's ratios: nu_ji / E_j = nu_ij / E_i.
        let nu_yx = self.nu_xy * (self.ey_mpa / self.ex_mpa);
        let nu_zy = self.nu_yz * (self.ez_mpa / self.ey_mpa);
        let nu_zx = self.nu_xz * (self.ez_mpa / self.ex_mpa);

        // Sylvester leading principal minors of the symmetric 3x3 normal compliance matrix.
        if 1.0 - self.nu_xy * nu_yx <= 0.0
            || 1.0 - self.nu_yz * nu_zy <= 0.0
            || 1.0 - self.nu_xz * nu_zx <= 0.0
        {
            return Err(SimError::InvalidParameter(
                "orthotropic Poisson ratios violate pairwise thermodynamic stability (nu_ij * nu_ji < 1)"
                    .to_string(),
            ));
        }

        let delta = 1.0
            - self.nu_xy * nu_yx
            - self.nu_yz * nu_zy
            - self.nu_xz * nu_zx
            - 2.0 * self.nu_xy * self.nu_yz * nu_zx;
        if !delta.is_finite() || delta <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "orthotropic elasticity matrix fails Sylvester positive-definite check (delta={delta})"
            )));
        }

        // Check orientation_q is right-handed orthogonal: Q^T Q = I and det(Q) = +1.
        for row in &self.orientation_q {
            for &v in row {
                if !v.is_finite() {
                    return Err(SimError::InvalidParameter(
                        "orientation_q contains non-finite entry".to_string(),
                    ));
                }
            }
        }
        let q = &self.orientation_q;
        for i in 0..3 {
            for j in 0..3 {
                let dot = q[0][i] * q[0][j] + q[1][i] * q[1][j] + q[2][i] * q[2][j];
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > 1e-6 {
                    return Err(SimError::InvalidParameter(format!(
                        "orientation_q is not orthogonal at ({i},{j}): got {dot}, expected {expected}"
                    )));
                }
            }
        }
        let det_q = q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1])
            - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0])
            + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
        if (det_q - 1.0).abs() > 1e-5 {
            return Err(SimError::InvalidParameter(format!(
                "orientation_q must be a proper rotation with det(Q)=+1, got {det_q}"
            )));
        }

        let strengths = [
            ("xt_mpa", self.xt_mpa),
            ("xc_mpa", self.xc_mpa),
            ("yt_mpa", self.yt_mpa),
            ("yc_mpa", self.yc_mpa),
            ("zt_mpa", self.zt_mpa),
            ("zc_mpa", self.zc_mpa),
            ("sxy_mpa", self.sxy_mpa),
            ("syz_mpa", self.syz_mpa),
            ("sxz_mpa", self.sxz_mpa),
        ];
        for (name, val) in strengths {
            if !val.is_finite() || val <= 0.0 {
                return Err(SimError::InvalidParameter(format!(
                    "orthotropic strength {name} must be finite and > 0, got {val}"
                )));
            }
        }

        Ok(())
    }

    /// Computes the symmetric 6x6 orthotropic stiffness matrix `D_mat` in material coordinates
    /// in MPa using Voigt order `[xx, yy, zz, xy, yz, xz]`.
    pub fn material_stiffness_6x6(&self) -> Result<[[f64; 6]; 6], SimError> {
        self.validate()?;
        let nu_yx = self.nu_xy * (self.ey_mpa / self.ex_mpa);
        let nu_zy = self.nu_yz * (self.ez_mpa / self.ey_mpa);
        let nu_zx = self.nu_xz * (self.ez_mpa / self.ex_mpa);
        let delta = 1.0
            - self.nu_xy * nu_yx
            - self.nu_yz * nu_zy
            - self.nu_xz * nu_zx
            - 2.0 * self.nu_xy * self.nu_yz * nu_zx;
        let inv_delta = delta.recip();

        let c11 = self.ex_mpa * (1.0 - self.nu_yz * nu_zy) * inv_delta;
        let c22 = self.ey_mpa * (1.0 - self.nu_xz * nu_zx) * inv_delta;
        let c33 = self.ez_mpa * (1.0 - self.nu_xy * nu_yx) * inv_delta;
        let c12 = self.ex_mpa * (nu_yx + self.nu_yz * nu_zx) * inv_delta;
        let c13 = self.ex_mpa * (nu_zx + nu_yx * nu_zy) * inv_delta;
        let c23 = self.ey_mpa * (nu_zy + self.nu_xy * nu_zx) * inv_delta;

        Ok([
            [c11, c12, c13, 0.0, 0.0, 0.0],
            [c12, c22, c23, 0.0, 0.0, 0.0],
            [c13, c23, c33, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, self.g_xy_mpa, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, self.g_yz_mpa, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, self.g_xz_mpa],
        ])
    }

    /// Rotates the 6x6 orthotropic stiffness matrix into global coordinates via the 3D Bond
    /// transformation `D_global = M_sigma(Q) * D_mat * M_sigma(Q)^T`.
    pub fn rotated_stiffness_6x6(&self) -> Result<[[f64; 6]; 6], SimError> {
        let d_mat = self.material_stiffness_6x6()?;
        let m = bond_stress_matrix(&self.orientation_q);

        let mut tmp = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for k in 0..6 {
                let mut sum = 0.0_f64;
                for j in 0..6 {
                    sum += m[i][j] * d_mat[j][k];
                }
                tmp[i][k] = sum;
            }
        }

        let mut d_glob = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut sum = 0.0_f64;
                for k in 0..6 {
                    sum += tmp[i][k] * m[j][k];
                }
                d_glob[i][j] = sum;
            }
        }
        // Enforce exact floating-point symmetry.
        for i in 0..6 {
            for j in (i + 1)..6 {
                let avg = 0.5 * (d_glob[i][j] + d_glob[j][i]);
                d_glob[i][j] = avg;
                d_glob[j][i] = avg;
            }
        }
        Ok(d_glob)
    }

    /// Evaluates the 3D Tsai-Wu interactive failure index `I_TW` for a stress tensor expressed in
    /// the material coordinate frame `[s11, s22, s33, s12, s23, s13]` in MPa. Failure is predicted
    /// when `I_TW >= 1.0`.
    pub fn tsai_wu_index(&self, stress_material_mpa: [f64; 6]) -> Result<f64, SimError> {
        self.validate()?;
        for &v in &stress_material_mpa {
            if !v.is_finite() {
                return Err(SimError::InvalidParameter(
                    "stress tensor contains non-finite component".to_string(),
                ));
            }
        }

        let [s1, s2, s3, t12, t23, t13] = stress_material_mpa;
        let f1 = self.xt_mpa.recip() - self.xc_mpa.recip();
        let f2 = self.yt_mpa.recip() - self.yc_mpa.recip();
        let f3 = self.zt_mpa.recip() - self.zc_mpa.recip();

        let f11 = (self.xt_mpa * self.xc_mpa).recip();
        let f22 = (self.yt_mpa * self.yc_mpa).recip();
        let f33 = (self.zt_mpa * self.zc_mpa).recip();

        let f12 = -0.5 * (f11 * f22).sqrt();
        let f23 = -0.5 * (f22 * f33).sqrt();
        let f13 = -0.5 * (f11 * f33).sqrt();

        let idx = f1 * s1
            + f2 * s2
            + f3 * s3
            + f11 * s1 * s1
            + f22 * s2 * s2
            + f33 * s3 * s3
            + (t12 * t12) / (self.sxy_mpa * self.sxy_mpa)
            + (t23 * t23) / (self.syz_mpa * self.syz_mpa)
            + (t13 * t13) / (self.sxz_mpa * self.sxz_mpa)
            + 2.0 * f12 * s1 * s2
            + 2.0 * f23 * s2 * s3
            + 2.0 * f13 * s1 * s3;
        Ok(idx)
    }

    /// Rotates a global-frame Cauchy stress `[sxx, syy, szz, sxy, syz, sxz]` into the material
    /// frame (`sigma_mat = Q^T * sigma_global * Q`) and evaluates [`Self::tsai_wu_index`].
    pub fn tsai_wu_index_global(&self, stress_global_mpa: [f64; 6]) -> Result<f64, SimError> {
        let stress_mat = rotate_stress_global_to_material(&self.orientation_q, stress_global_mpa);
        self.tsai_wu_index(stress_mat)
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
    pub fn validate(&self) -> Result<(), SimError> {
        if !self.ultimate_tensile_mpa.is_finite() || self.ultimate_tensile_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "ultimate_tensile_mpa must be finite and > 0, got {}",
                self.ultimate_tensile_mpa
            )));
        }
        if !self.endurance_limit_mpa.is_finite() || self.endurance_limit_mpa <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "endurance_limit_mpa must be finite and > 0, got {}",
                self.endurance_limit_mpa
            )));
        }
        if !self.basquin_exponent.is_finite() || self.basquin_exponent >= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "basquin_exponent must be finite and < 0, got {}",
                self.basquin_exponent
            )));
        }
        if !self.endurance_cycles.is_finite() || self.endurance_cycles <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "endurance_cycles must be finite and > 0, got {}",
                self.endurance_cycles
            )));
        }
        if !self.target_cycles.is_finite() || self.target_cycles <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "target_cycles must be finite and > 0, got {}",
                self.target_cycles
            )));
        }
        if !self.stress_ratio_r.is_finite() || self.stress_ratio_r > 1.0 {
            return Err(SimError::InvalidParameter(format!(
                "stress_ratio_r must be finite and <= 1.0, got {}",
                self.stress_ratio_r
            )));
        }
        Ok(())
    }

    /// Evaluates the S-N fatigue strength `S_f(N)` in MPa at `cycles` using the Basquin law
    /// capped at `ultimate_tensile_mpa` and floored at `endurance_limit_mpa` for `N >= N_e`.
    pub fn fatigue_strength_at_cycles(&self, cycles: f64) -> Result<f64, SimError> {
        self.validate()?;
        if !cycles.is_finite() || cycles <= 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "cycles must be finite and > 0, got {cycles}"
            )));
        }
        if cycles >= self.endurance_cycles {
            Ok(self.endurance_limit_mpa)
        } else {
            let sn = self.endurance_limit_mpa
                * (cycles / self.endurance_cycles).powf(self.basquin_exponent);
            Ok(sn.min(self.ultimate_tensile_mpa))
        }
    }
}

/// Computes the modified Goodman high-cycle fatigue safety factor
/// `n_f = 1 / (sigma_a / S_f(N) + max(sigma_m, 0) / S_ut)` for alternating stress `sigma_a_mpa`
/// (`>= 0`) and mean stress `sigma_m_mpa`. Returns `f64::INFINITY` when both damage terms vanish.
pub fn compute_goodman_safety_factor(
    sigma_a_mpa: f64,
    sigma_m_mpa: f64,
    spec: &FatigueSpec,
) -> Result<f64, SimError> {
    spec.validate()?;
    if !sigma_a_mpa.is_finite() || sigma_a_mpa < 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "alternating stress sigma_a_mpa must be finite and >= 0, got {sigma_a_mpa}"
        )));
    }
    if !sigma_m_mpa.is_finite() {
        return Err(SimError::InvalidParameter(format!(
            "mean stress sigma_m_mpa must be finite, got {sigma_m_mpa}"
        )));
    }
    let sf_n = spec.fatigue_strength_at_cycles(spec.target_cycles)?;
    let damage = sigma_a_mpa / sf_n + sigma_m_mpa.max(0.0) / spec.ultimate_tensile_mpa;
    if damage <= 0.0 {
        Ok(f64::INFINITY)
    } else {
        Ok(damage.recip())
    }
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
    /// Global free-DOF equilibrium residual Euclidean norm `||K_ff u_f - rhs||_2`.
    pub equilibrium_residual: f64,
}

/// Solves 3D linear static orthotropic elasticity on a `Tet4` or `Tet10` mesh using
/// [`OrthotropicMaterial::rotated_stiffness_6x6`] and `numr` preconditioned conjugate gradient,
/// then evaluates per-element Tsai-Wu failure indices and optional Goodman / S-N fatigue safety factors.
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
    if let Some(spec) = fatigue {
        spec.validate()?;
    }

    check_float_dtype::<R>(dtype)?;
    validate_mesh_for_fea(mesh)?;
    check_geometric_rigid_body_modes(mesh, bcs)?;
    let d_global = material.rotated_stiffness_6x6()?;

    let n_nodes = mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let k_global = assemble_tet_stiffness(mesh, &d_global, None)?;
    let f_global = assemble_structural_loads(mesh, loads, tractions)?;

    let (fixed_mask, prescribed_vals) = collect_dirichlet_maps(n_nodes, bcs)?;
    let (free_dofs, cons_dofs, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_vals);

    let (full_u, equilibrium_residual) = solve_partitioned_static_with_config::<R>(
        client, &k_global, &f_global, &free_dofs, &cons_dofs, &u_c, n_dof, config, dtype,
    )?;

    let mut displacements_mm = Vec::with_capacity(n_nodes);
    let mut max_displacement_mm = 0.0_f64;
    for ni in 0..n_nodes {
        let disp = [full_u[3 * ni], full_u[3 * ni + 1], full_u[3 * ni + 2]];
        max_displacement_mm = max_displacement_mm.max(norm3(disp));
        displacements_mm.push(disp);
    }

    let (element_von_mises_mpa, element_tsai_wu_index, nodal_stress_mpa) =
        recover_orthotropic_stresses(mesh, material, &d_global, &full_u)?;

    let max_von_mises_mpa = element_von_mises_mpa
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let max_tsai_wu_index = element_tsai_wu_index
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.0);

    let (element_fatigue_safety_factor, min_fatigue_safety_factor) = if let Some(spec) = fatigue {
        let mut sfs = Vec::with_capacity(element_von_mises_mpa.len());
        let mut min_sf = f64::INFINITY;
        for &sigma_max in &element_von_mises_mpa {
            let sigma_a = 0.5 * (1.0 - spec.stress_ratio_r) * sigma_max;
            let sigma_m = 0.5 * (1.0 + spec.stress_ratio_r) * sigma_max;
            let sf = compute_goodman_safety_factor(sigma_a, sigma_m, spec)?;
            min_sf = min_sf.min(sf);
            sfs.push(sf);
        }
        (Some(sfs), Some(min_sf))
    } else {
        (None, None)
    };

    Ok(OrthotropicFeaResult {
        displacements_mm,
        element_von_mises_mpa,
        element_tsai_wu_index,
        element_fatigue_safety_factor,
        nodal_stress_mpa,
        max_displacement_mm,
        max_von_mises_mpa,
        max_tsai_wu_index,
        min_fatigue_safety_factor,
        equilibrium_residual,
    })
}

type RecoveredOrthotropic = (Vec<f64>, Vec<f64>, Vec<[f64; 6]>);

fn recover_orthotropic_stresses(
    mesh: &TetMesh,
    material: &OrthotropicMaterial,
    d_global: &[[f64; 6]; 6],
    full_u: &[f64],
) -> Result<RecoveredOrthotropic, SimError> {
    let n_nodes = mesh.nodes.len();
    let mut elem_vm = Vec::with_capacity(mesh.elements.len());
    let mut elem_tw = Vec::with_capacity(mesh.elements.len());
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
                let s = stress_from_b(b_slice, d_global, &u_e[..edof], edof);
                elem_vm.push(von_mises_stress(s));
                elem_tw.push(material.tsai_wu_index_global(s)?);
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
                let mut max_gp_tw = f64::NEG_INFINITY;
                for (g, (l, _)) in tet_gauss4().iter().enumerate() {
                    let (_, _, grads) = tet10_eval_jacobian(&coords, *l);
                    b_matrix_at_grads(&grads, b_slice);
                    let sig = stress_from_b(b_slice, d_global, &u_e[..edof], edof);
                    gp_sig[g] = sig;
                    max_gp_vm = max_gp_vm.max(von_mises_stress(sig));
                    max_gp_tw = max_gp_tw.max(material.tsai_wu_index_global(sig)?);
                }
                elem_vm.push(max_gp_vm);
                elem_tw.push(max_gp_tw);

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
    Ok((elem_vm, elem_tw, nodal_stress_mpa))
}

fn bond_stress_matrix(q: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let mut m = [[0.0_f64; 6]; 6];
    for (p, &(i, j)) in VOIGT_PAIRS.iter().enumerate() {
        for (r, &(k, l)) in VOIGT_PAIRS.iter().enumerate() {
            m[p][r] = if k == l {
                q[i][k] * q[j][k]
            } else {
                q[i][k] * q[j][l] + q[i][l] * q[j][k]
            };
        }
    }
    m
}

fn rotate_stress_global_to_material(q: &[[f64; 3]; 3], s_glob: [f64; 6]) -> [f64; 6] {
    let sg = [
        [s_glob[0], s_glob[3], s_glob[5]],
        [s_glob[3], s_glob[1], s_glob[4]],
        [s_glob[5], s_glob[4], s_glob[2]],
    ];
    // s_mat = Q^T * sg * Q.
    let mut qt_s = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            qt_s[i][j] = q[0][i] * sg[0][j] + q[1][i] * sg[1][j] + q[2][i] * sg[2][j];
        }
    }
    let mut sm = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            sm[i][j] = qt_s[i][0] * q[0][j] + qt_s[i][1] * q[1][j] + qt_s[i][2] * q[2][j];
        }
    }
    [sm[0][0], sm[1][1], sm[2][2], sm[0][1], sm[1][2], sm[0][2]]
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
