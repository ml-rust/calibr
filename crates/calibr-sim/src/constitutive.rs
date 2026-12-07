//! Decoupled hyperelastic constitutive models (Neo-Hookean, Mooney-Rivlin, and Ogden)
//! with exact 2nd Piola-Kirchhoff stress, Cauchy stress, and consistent material/spatial tangents.

use serde::{Deserialize, Serialize};

use crate::error::SimError;

/// Voigt component index mapping `(i, j)` for `[xx, yy, zz, xy, yz, xz]`.
const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

/// Decoupled compressible hyperelastic strain-energy model `Psi(F) = Psi_iso(C_bar) + Psi_vol(J)`
/// with volumetric penalty `Psi_vol(J) = 0.5 * kappa * (0.5 * (J^2 - 1) - ln J)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HyperelasticModel {
    /// Compressible Neo-Hookean model: `Psi_iso = 0.5 * mu * (I1_bar - 3)`.
    NeoHookean {
        /// Initial shear modulus `mu` in MPa (`> 0`).
        mu_mpa: f64,
        /// Initial bulk modulus `kappa` in MPa (`> 0`).
        kappa_mpa: f64,
    },
    /// Two-parameter Mooney-Rivlin model: `Psi_iso = c10 * (I1_bar - 3) + c01 * (I2_bar - 3)`.
    MooneyRivlin {
        /// First isochoric invariant coefficient `c10` in MPa (`>= 0`).
        c10_mpa: f64,
        /// Second isochoric invariant coefficient `c01` in MPa (`>= 0`).
        c01_mpa: f64,
        /// Initial bulk modulus `kappa` in MPa (`> 0`).
        kappa_mpa: f64,
    },
    /// Multi-term Ogden model in principal isochoric stretches:
    /// `Psi_iso = sum_p (mu_p / alpha_p) * (lambda1_bar^alpha_p + lambda2_bar^alpha_p + lambda3_bar^alpha_p - 3)`.
    Ogden {
        /// Pairs `(mu_p_mpa, alpha_p)` satisfying `mu_p * alpha_p > 0` and `alpha_p != 0`.
        terms: Vec<(f64, f64)>,
        /// Initial bulk modulus `kappa` in MPa (`> 0`).
        kappa_mpa: f64,
    },
}

impl HyperelasticModel {
    /// Checks physical validity and positive-definiteness of the hyperelastic parameters.
    pub fn validate(&self) -> Result<(), SimError> {
        match self {
            Self::NeoHookean { mu_mpa, kappa_mpa } => {
                if !mu_mpa.is_finite() || *mu_mpa <= 0.0 {
                    return Err(SimError::InvalidParameter(format!(
                        "NeoHookean mu_mpa must be finite and > 0, got {mu_mpa}"
                    )));
                }
                check_positive_kappa(*kappa_mpa)?;
            }
            Self::MooneyRivlin {
                c10_mpa,
                c01_mpa,
                kappa_mpa,
            } => {
                if !c10_mpa.is_finite() || !c01_mpa.is_finite() {
                    return Err(SimError::InvalidParameter(
                        "MooneyRivlin c10_mpa and c01_mpa must be finite".to_string(),
                    ));
                }
                if *c10_mpa < 0.0 || *c01_mpa < 0.0 || (*c10_mpa + *c01_mpa) <= 0.0 {
                    return Err(SimError::InvalidParameter(format!(
                        "MooneyRivlin requires c10_mpa >= 0, c01_mpa >= 0, and c10 + c01 > 0, got ({c10_mpa}, {c01_mpa})"
                    )));
                }
                check_positive_kappa(*kappa_mpa)?;
            }
            Self::Ogden { terms, kappa_mpa } => {
                if terms.is_empty() {
                    return Err(SimError::InvalidParameter(
                        "Ogden model requires at least one (mu_p, alpha_p) term".to_string(),
                    ));
                }
                for (idx, &(mu_p, alpha_p)) in terms.iter().enumerate() {
                    if !mu_p.is_finite() || !alpha_p.is_finite() {
                        return Err(SimError::InvalidParameter(format!(
                            "Ogden term {idx} contains non-finite parameter ({mu_p}, {alpha_p})"
                        )));
                    }
                    if alpha_p == 0.0 || mu_p * alpha_p <= 0.0 {
                        return Err(SimError::InvalidParameter(format!(
                            "Ogden term {idx} must satisfy alpha_p != 0 and mu_p * alpha_p > 0, got ({mu_p}, {alpha_p})"
                        )));
                    }
                }
                check_positive_kappa(*kappa_mpa)?;
            }
        }
        Ok(())
    }

    fn kappa_mpa(&self) -> f64 {
        match self {
            Self::NeoHookean { kappa_mpa, .. }
            | Self::MooneyRivlin { kappa_mpa, .. }
            | Self::Ogden { kappa_mpa, .. } => *kappa_mpa,
        }
    }
}

fn check_positive_kappa(kappa_mpa: f64) -> Result<(), SimError> {
    if !kappa_mpa.is_finite() || kappa_mpa <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "hyperelastic kappa_mpa must be finite and > 0, got {kappa_mpa}"
        )));
    }
    Ok(())
}

/// Constitutive evaluation outputs for a 3D deformation gradient `F`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyperelasticResponse {
    /// Total Helmholtz strain energy density `Psi(F)` in MPa (`N*mm/mm^3`).
    pub strain_energy_mpa: f64,
    /// Volume ratio `J = det(F) > 0`.
    pub jacobian: f64,
    /// 2nd Piola-Kirchhoff stress `S` in MPa in Voigt order `[xx, yy, zz, xy, yz, xz]`.
    pub second_pk_stress_mpa: [f64; 6],
    /// Cauchy stress `sigma = (1/J) F S F^T` in MPa in Voigt order `[xx, yy, zz, xy, yz, xz]`.
    pub cauchy_stress_mpa: [f64; 6],
    /// Consistent material elasticity tangent `C_4 = 2 dS/dC` in MPa in 6x6 Voigt form.
    pub material_tangent_mpa: [[f64; 6]; 6],
    /// Consistent spatial elasticity tangent `c_4 = (1/J) (F ox F) : C_4 : (F ox F)^T` in MPa.
    pub spatial_tangent_mpa: [[f64; 6]; 6],
}

/// Evaluates strain energy, 2nd Piola-Kirchhoff stress, Cauchy stress, and consistent
/// material and spatial 6x6 tangent moduli for a decoupled hyperelastic model at deformation
/// gradient `f`.
pub fn evaluate_hyperelastic(
    model: &HyperelasticModel,
    f: &[[f64; 3]; 3],
) -> Result<HyperelasticResponse, SimError> {
    model.validate()?;
    for row in f {
        for &v in row {
            if !v.is_finite() {
                return Err(SimError::InvalidParameter(
                    "deformation gradient F contains non-finite entry".to_string(),
                ));
            }
        }
    }

    let j = det_3x3(f);
    if !j.is_finite() || j <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "deformation gradient F must satisfy det(F) > 0, got {j}"
        )));
    }

    let c = mat3_transpose_mul(f, f);
    let c_inv = invert_symmetric_3x3(&c, j * j)?;
    let kappa = model.kappa_mpa();

    // Volumetric contribution: Psi_vol(J) = 0.5 * kappa * (0.5 * (J^2 - 1) - ln(J)).
    let j2 = j * j;
    let psi_vol = 0.5 * kappa * (0.5 * (j2 - 1.0) - j.ln());
    let jp = 0.5 * kappa * (j2 - 1.0);
    let mut s_vol = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            s_vol[i][k] = jp * c_inv[i][k];
        }
    }

    let mut c_vol = [[0.0_f64; 6]; 6];
    let bulk_coeff = kappa * j2;
    let geom_coeff = kappa * (j2 - 1.0);
    for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
            let i_cinv = 0.5 * (c_inv[i][m] * c_inv[k][n] + c_inv[i][n] * c_inv[k][m]);
            c_vol[p][q] = bulk_coeff * c_inv[i][k] * c_inv[m][n] - geom_coeff * i_cinv;
        }
    }

    // Isochoric contribution.
    let (psi_iso, s_iso, c_iso) = match model {
        HyperelasticModel::NeoHookean { mu_mpa, .. } => {
            eval_mooney_rivlin_iso(0.5 * *mu_mpa, 0.0, &c, &c_inv, j)
        }
        HyperelasticModel::MooneyRivlin {
            c10_mpa, c01_mpa, ..
        } => eval_mooney_rivlin_iso(*c10_mpa, *c01_mpa, &c, &c_inv, j),
        HyperelasticModel::Ogden { terms, .. } => eval_ogden_iso(terms, &c, j)?,
    };

    let mut s_tot = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            s_tot[i][k] = s_iso[i][k] + s_vol[i][k];
        }
    }

    let mut c_mat = [[0.0_f64; 6]; 6];
    for p in 0..6 {
        for q in 0..6 {
            c_mat[p][q] = c_iso[p][q] + c_vol[p][q];
        }
    }

    let sigma = push_forward_stress(f, &s_tot, j);
    let c_spat = push_forward_tangent(f, &c_mat, j);

    Ok(HyperelasticResponse {
        strain_energy_mpa: psi_iso + psi_vol,
        jacobian: j,
        second_pk_stress_mpa: sym3_to_voigt(&s_tot),
        cauchy_stress_mpa: sym3_to_voigt(&sigma),
        material_tangent_mpa: c_mat,
        spatial_tangent_mpa: c_spat,
    })
}

type IsochoricEval = (f64, [[f64; 3]; 3], [[f64; 6]; 6]);

fn eval_mooney_rivlin_iso(
    c10: f64,
    c01: f64,
    c: &[[f64; 3]; 3],
    c_inv: &[[f64; 3]; 3],
    j: f64,
) -> IsochoricEval {
    let jm23 = j.powf(-2.0 / 3.0);
    let jm43 = jm23 * jm23;

    let mut c_bar = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            c_bar[i][k] = jm23 * c[i][k];
        }
    }

    let i1 = c[0][0] + c[1][1] + c[2][2];
    let tr_c2 = frobenius_sq_3x3(c);
    let i1_bar = jm23 * i1;
    let tr_cbar2 = jm43 * tr_c2;
    let i2_bar = 0.5 * (i1_bar * i1_bar - tr_cbar2);

    let psi_iso = c10 * (i1_bar - 3.0) + c01 * (i2_bar - 3.0);

    // Fictitious 2nd PK stress S_bar = 2 dPsi_iso/dC_bar = 2((c10 + c01 I1_bar) I - c01 C_bar).
    let a_id = 2.0 * (c10 + c01 * i1_bar);
    let b_cb = -2.0 * c01;
    let mut s_bar = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let delta = if i == k { 1.0 } else { 0.0 };
            s_bar[i][k] = a_id * delta + b_cb * c_bar[i][k];
        }
    }

    // Scalar contraction alpha = S_bar : C_bar.
    let mut alpha = 0.0_f64;
    for i in 0..3 {
        for k in 0..3 {
            alpha += s_bar[i][k] * c_bar[i][k];
        }
    }

    // Projected isochoric 2nd PK stress: S_iso = J^(-2/3) S_bar - (1/3) alpha C^{-1}.
    let mut s_iso = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            s_iso[i][k] = jm23 * s_bar[i][k] - (alpha / 3.0) * c_inv[i][k];
        }
    }

    // DEV(I) = I - (1/3) I1 C^{-1}.
    let mut dev_id = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let delta = if i == k { 1.0 } else { 0.0 };
            dev_id[i][k] = delta - (i1 / 3.0) * c_inv[i][k];
        }
    }

    let mut c_iso = [[0.0_f64; 6]; 6];
    let four_c01_jm43 = 4.0 * c01 * jm43;
    let two_thirds_alpha = (2.0 / 3.0) * alpha;
    let two_thirds = 2.0 / 3.0;

    for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
            let i_sym = 0.5 * (kron(i, m) * kron(k, n) + kron(i, n) * kron(k, m));
            let i_cinv = 0.5 * (c_inv[i][m] * c_inv[k][n] + c_inv[i][n] * c_inv[k][m]);

            // P : (I ox I - I_sym) : P^T
            let p_id_pt = dev_id[i][k] * dev_id[m][n];
            let p_isym_pt = i_sym - (1.0 / 3.0) * (c_inv[i][k] * c[m][n] + c[i][k] * c_inv[m][n])
                + (tr_c2 / 9.0) * c_inv[i][k] * c_inv[m][n];
            let term_fict = four_c01_jm43 * (p_id_pt - p_isym_pt);

            let term_geom = two_thirds_alpha * (i_cinv - (1.0 / 3.0) * c_inv[i][k] * c_inv[m][n]);
            let term_cross = -two_thirds * (c_inv[i][k] * s_iso[m][n] + s_iso[i][k] * c_inv[m][n]);

            c_iso[p][q] = term_fict + term_geom + term_cross;
        }
    }

    (psi_iso, s_iso, c_iso)
}

fn eval_ogden_iso(
    terms: &[(f64, f64)],
    c: &[[f64; 3]; 3],
    j: f64,
) -> Result<IsochoricEval, SimError> {
    let (eigvals, eigvecs) = jacobi_eigen_sym_3x3(c)?;
    let mut lam = [0.0_f64; 3];
    let mut lam2 = [0.0_f64; 3];
    for a in 0..3 {
        if !eigvals[a].is_finite() || eigvals[a] <= 0.0 {
            return Err(SimError::Solver(format!(
                "right Cauchy-Green tensor C has non-positive eigenvalue {}",
                eigvals[a]
            )));
        }
        lam2[a] = eigvals[a];
        lam[a] = eigvals[a].sqrt();
    }

    let jm13 = j.powf(-1.0 / 3.0);
    let lam_bar = [lam[0] * jm13, lam[1] * jm13, lam[2] * jm13];

    let mut psi_iso = 0.0_f64;
    let mut tau_bar = [0.0_f64; 3];
    let mut gamma_bar = [0.0_f64; 3];

    for &(mu_p, alpha_p) in terms {
        let mut sum_pow = 0.0_f64;
        for a in 0..3 {
            let lp = lam_bar[a].powf(alpha_p);
            sum_pow += lp;
            tau_bar[a] += mu_p * lp;
            gamma_bar[a] += mu_p * alpha_p * lp;
        }
        psi_iso += (mu_p / alpha_p) * (sum_pow - 3.0);
    }

    let mean_tau_bar = (tau_bar[0] + tau_bar[1] + tau_bar[2]) / 3.0;
    let sum_gamma_bar = gamma_bar[0] + gamma_bar[1] + gamma_bar[2];

    let mut tau_iso = [0.0_f64; 3];
    let mut s_prin = [0.0_f64; 3];
    for a in 0..3 {
        tau_iso[a] = tau_bar[a] - mean_tau_bar;
        s_prin[a] = tau_iso[a] / lam2[a];
    }

    // Structural tensors M_A = N_A ox N_A in Voigt order.
    let mut m_voigt = [[0.0_f64; 6]; 3];
    let mut s_iso = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        let na = eigvecs[a];
        for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            m_voigt[a][p] = na[i] * na[k];
        }
        for i in 0..3 {
            for k in 0..3 {
                s_iso[i][k] += s_prin[a] * na[i] * na[k];
            }
        }
    }

    // Principal modulus matrix c_AB = (1 / (lam_A^2 lam_B^2)) (H_AB - 2 delta_AB tau_iso_A).
    let mut c_ab = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            let h_ab =
                delta * gamma_bar[a] - (gamma_bar[a] + gamma_bar[b]) / 3.0 + sum_gamma_bar / 9.0;
            c_ab[a][b] = (h_ab - 2.0 * delta * tau_iso[a]) / (lam2[a] * lam2[b]);
        }
    }

    let mut c_iso = [[0.0_f64; 6]; 6];
    for a in 0..3 {
        for b in 0..3 {
            let cab = c_ab[a][b];
            for p in 0..6 {
                for q in 0..6 {
                    c_iso[p][q] += cab * m_voigt[a][p] * m_voigt[b][q];
                }
            }
        }
    }

    // Eigenbasis rotation terms for unordered pairs (a < b).
    for (a, b) in [(0usize, 1usize), (1, 2), (0, 2)] {
        let diff = lam2[a] - lam2[b];
        let scale = lam2[a].max(lam2[b]);
        let g_ab = if diff.abs() > 1e-8 * scale {
            2.0 * (s_prin[a] - s_prin[b]) / diff
        } else {
            // Exact L'Hopital limit as lam_b -> lam_a.
            c_ab[a][a] - c_ab[a][b]
        };
        let coeff = 2.0 * g_ab;
        let na = eigvecs[a];
        let nb = eigvecs[b];
        let mut mab = [0.0_f64; 6];
        for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            mab[p] = 0.5 * (na[i] * nb[k] + nb[i] * na[k]);
        }
        for p in 0..6 {
            for q in 0..6 {
                c_iso[p][q] += coeff * mab[p] * mab[q];
            }
        }
    }

    Ok((psi_iso, s_iso, c_iso))
}

/// Cyclic Jacobi spectral decomposition for a 3x3 symmetric matrix.
/// Returns `(eigenvalues, eigenvectors)` where `eigenvectors[a]` is the unit eigenvector for `eigenvalues[a]`.
fn jacobi_eigen_sym_3x3(mat: &[[f64; 3]; 3]) -> Result<([f64; 3], [[f64; 3]; 3]), SimError> {
    let mut a = *mat;
    // Symmetrize input defensively.
    a[0][1] = 0.5 * (a[0][1] + a[1][0]);
    a[1][0] = a[0][1];
    a[0][2] = 0.5 * (a[0][2] + a[2][0]);
    a[2][0] = a[0][2];
    a[1][2] = 0.5 * (a[1][2] + a[2][1]);
    a[2][1] = a[1][2];

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..50 {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        let diag_scale = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs()).max(1.0);
        if off <= 1e-15 * diag_scale {
            break;
        }
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1e-15 * diag_scale {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = (1.0 + t * t).sqrt().recip();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for v_row in &mut v {
                let vip = v_row[p];
                let viq = v_row[q];
                v_row[p] = c * vip - s * viq;
                v_row[q] = s * vip + c * viq;
            }
        }
    }

    let eigvals = [a[0][0], a[1][1], a[2][2]];
    let eigvecs = [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ];
    if eigvals.iter().any(|x| !x.is_finite()) {
        return Err(SimError::Solver(
            "Jacobi spectral decomposition produced non-finite eigenvalue".to_string(),
        ));
    }
    Ok((eigvals, eigvecs))
}

#[inline]
fn kron(i: usize, j: usize) -> f64 {
    if i == j { 1.0 } else { 0.0 }
}

fn det_3x3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mat3_transpose_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
        }
    }
    out
}

fn invert_symmetric_3x3(c: &[[f64; 3]; 3], det_hint: f64) -> Result<[[f64; 3]; 3], SimError> {
    let det = det_3x3(c);
    if !det.is_finite() || det <= 1e-30 * det_hint.abs().max(1.0) {
        return Err(SimError::Solver(format!(
            "singular right Cauchy-Green tensor C (det={det})"
        )));
    }
    let inv_det = det.recip();
    let inv = [
        [
            (c[1][1] * c[2][2] - c[1][2] * c[2][1]) * inv_det,
            (c[0][2] * c[2][1] - c[0][1] * c[2][2]) * inv_det,
            (c[0][1] * c[1][2] - c[0][2] * c[1][1]) * inv_det,
        ],
        [
            (c[0][2] * c[2][1] - c[0][1] * c[2][2]) * inv_det,
            (c[0][0] * c[2][2] - c[0][2] * c[2][0]) * inv_det,
            (c[0][2] * c[1][0] - c[0][0] * c[1][2]) * inv_det,
        ],
        [
            (c[0][1] * c[1][2] - c[0][2] * c[1][1]) * inv_det,
            (c[0][2] * c[1][0] - c[0][0] * c[1][2]) * inv_det,
            (c[0][0] * c[1][1] - c[0][1] * c[1][0]) * inv_det,
        ],
    ];
    Ok(inv)
}

fn frobenius_sq_3x3(m: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0_f64;
    for row in m {
        for &v in row {
            sum += v * v;
        }
    }
    sum
}

fn sym3_to_voigt(m: &[[f64; 3]; 3]) -> [f64; 6] {
    [
        m[0][0],
        m[1][1],
        m[2][2],
        0.5 * (m[0][1] + m[1][0]),
        0.5 * (m[1][2] + m[2][1]),
        0.5 * (m[0][2] + m[2][0]),
    ]
}

fn push_forward_stress(f: &[[f64; 3]; 3], s: &[[f64; 3]; 3], j: f64) -> [[f64; 3]; 3] {
    let inv_j = j.recip();
    let mut fs = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            fs[i][k] = f[i][0] * s[0][k] + f[i][1] * s[1][k] + f[i][2] * s[2][k];
        }
    }
    let mut sigma = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            sigma[i][k] = inv_j * (fs[i][0] * f[k][0] + fs[i][1] * f[k][1] + fs[i][2] * f[k][2]);
        }
    }
    sigma
}

fn push_forward_tangent(f: &[[f64; 3]; 3], c_mat: &[[f64; 6]; 6], j: f64) -> [[f64; 6]; 6] {
    let mut pf = [[0.0_f64; 6]; 6];
    for (p, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(m, n)) in VOIGT_PAIRS.iter().enumerate() {
            pf[p][q] = if m == n {
                f[i][m] * f[k][m]
            } else {
                f[i][m] * f[k][n] + f[i][n] * f[k][m]
            };
        }
    }

    let mut tmp = [[0.0_f64; 6]; 6];
    for p in 0..6 {
        for s in 0..6 {
            let mut sum = 0.0_f64;
            for q in 0..6 {
                sum += pf[p][q] * c_mat[q][s];
            }
            tmp[p][s] = sum;
        }
    }

    let inv_j = j.recip();
    let mut c_spat = [[0.0_f64; 6]; 6];
    for p in 0..6 {
        for r in 0..6 {
            let mut sum = 0.0_f64;
            for s in 0..6 {
                sum += tmp[p][s] * pf[r][s];
            }
            c_spat[p][r] = inv_j * sum;
        }
    }
    c_spat
}

#[cfg(test)]
mod tests {
    use super::{HyperelasticModel, evaluate_hyperelastic};

    /// Computes central finite-difference material tangent `2 dS/dC` directly from `evaluate_hyperelastic`
    /// by perturbing `F` via symmetric right stretch perturbation `C_pert = C + eps * E_q` and taking
    /// the unique symmetric square root `U_pert = sqrt(C_pert)` (since `S` depends only on `C`).
    fn finite_diff_material_tangent(
        model: &HyperelasticModel,
        f: &[[f64; 3]; 3],
        eps: f64,
    ) -> Result<[[f64; 6]; 6], Box<dyn std::error::Error>> {
        let c = super::mat3_transpose_mul(f, f);
        let mut c_fd = [[0.0_f64; 6]; 6];

        for (q, &(m, n)) in super::VOIGT_PAIRS.iter().enumerate() {
            let mut c_plus = c;
            let mut c_minus = c;
            if m == n {
                // dE_mm = eps => dC_mm = 2 * eps.
                c_plus[m][m] += 2.0 * eps;
                c_minus[m][m] -= 2.0 * eps;
            } else {
                // dGamma_mn = 2 dE_mn = eps => dC_mn = dC_nm = eps.
                c_plus[m][n] += eps;
                c_plus[n][m] += eps;
                c_minus[m][n] -= eps;
                c_minus[n][m] -= eps;
            }

            let u_plus = sym3_sqrt(&c_plus)?;
            let u_minus = sym3_sqrt(&c_minus)?;
            let s_plus = evaluate_hyperelastic(model, &u_plus)?.second_pk_stress_mpa;
            let s_minus = evaluate_hyperelastic(model, &u_minus)?.second_pk_stress_mpa;
            for p in 0..6 {
                c_fd[p][q] = (s_plus[p] - s_minus[p]) / (2.0 * eps);
            }
        }
        Ok(c_fd)
    }

    fn sym3_sqrt(c: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Box<dyn std::error::Error>> {
        let (vals, vecs) = super::jacobi_eigen_sym_3x3(c)?;
        let mut u = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            let s = vals[a].sqrt();
            let na = vecs[a];
            for i in 0..3 {
                for j in 0..3 {
                    u[i][j] += s * na[i] * na[j];
                }
            }
        }
        Ok(u)
    }

    #[test]
    fn hyperelastic_neo_hookean_mooney_rivlin_ogden_match_exact_uniaxial_and_shear_to_1e8()
    -> Result<(), Box<dyn std::error::Error>> {
        let mu = 1.5_f64;
        let kappa = 50.0_f64;
        let c10 = 0.55_f64;
        let c01 = 0.20_f64;
        let ogden_terms = vec![
            (0.63_f64, 1.3_f64),
            (0.0012_f64, 5.0_f64),
            (-0.01_f64, -2.0_f64),
        ];

        let nh = HyperelasticModel::NeoHookean {
            mu_mpa: mu,
            kappa_mpa: kappa,
        };
        let mr = HyperelasticModel::MooneyRivlin {
            c10_mpa: c10,
            c01_mpa: c01,
            kappa_mpa: kappa,
        };
        let og = HyperelasticModel::Ogden {
            terms: ogden_terms.clone(),
            kappa_mpa: kappa,
        };

        // 1. Incompressible uniaxial extension: F = diag(lam, lam^(-1/2), lam^(-1/2)), J = 1.
        for lam in [0.75_f64, 1.35, 1.85] {
            let lat = lam.powf(-0.5);
            let f_uni = [[lam, 0.0, 0.0], [0.0, lat, 0.0], [0.0, 0.0, lat]];

            let r_nh = evaluate_hyperelastic(&nh, &f_uni)?;
            let exact_nh_diff = mu * (lam * lam - lam.recip());
            let got_nh_diff = r_nh.cauchy_stress_mpa[0] - r_nh.cauchy_stress_mpa[1];
            assert!(
                (got_nh_diff - exact_nh_diff).abs() < 1e-8,
                "Neo-Hookean uniaxial mismatch at lam={lam}: got {got_nh_diff}, exact {exact_nh_diff}"
            );

            let r_mr = evaluate_hyperelastic(&mr, &f_uni)?;
            let exact_mr_diff = 2.0 * (c10 + c01 / lam) * (lam * lam - lam.recip());
            let got_mr_diff = r_mr.cauchy_stress_mpa[0] - r_mr.cauchy_stress_mpa[1];
            assert!(
                (got_mr_diff - exact_mr_diff).abs() < 1e-8,
                "Mooney-Rivlin uniaxial mismatch at lam={lam}: got {got_mr_diff}, exact {exact_mr_diff}"
            );

            let r_og = evaluate_hyperelastic(&og, &f_uni)?;
            let exact_og_diff: f64 = ogden_terms
                .iter()
                .map(|&(mp, ap)| mp * (lam.powf(ap) - lam.powf(-0.5 * ap)))
                .sum();
            let got_og_diff = r_og.cauchy_stress_mpa[0] - r_og.cauchy_stress_mpa[1];
            assert!(
                (got_og_diff - exact_og_diff).abs() < 1e-8,
                "Ogden uniaxial mismatch at lam={lam}: got {got_og_diff}, exact {exact_og_diff}"
            );
        }

        // 2. Simple shear: F = [[1, gamma, 0], [0, 1, 0], [0, 0, 1]], J = 1.
        for gamma in [0.15_f64, 0.55] {
            let f_sh = [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

            let r_nh = evaluate_hyperelastic(&nh, &f_sh)?;
            assert!(
                (r_nh.cauchy_stress_mpa[3] - mu * gamma).abs() < 1e-8,
                "Neo-Hookean shear stress mismatch"
            );
            assert!(
                ((r_nh.cauchy_stress_mpa[0] - r_nh.cauchy_stress_mpa[1]) - mu * gamma * gamma)
                    .abs()
                    < 1e-8,
                "Neo-Hookean normal stress difference mismatch"
            );

            let r_mr = evaluate_hyperelastic(&mr, &f_sh)?;
            let mu_mr = 2.0 * (c10 + c01);
            assert!(
                (r_mr.cauchy_stress_mpa[3] - mu_mr * gamma).abs() < 1e-8,
                "Mooney-Rivlin shear stress mismatch"
            );

            // Exact Ogden simple shear via principal stretch & Eulerian rotation angle.
            let r_og = evaluate_hyperelastic(&og, &f_sh)?;
            let l1 = 0.5 * (gamma + (gamma * gamma + 4.0).sqrt());
            let l2 = l1.recip();
            let tau1: f64 = ogden_terms.iter().map(|&(mp, ap)| mp * l1.powf(ap)).sum();
            let tau2: f64 = ogden_terms.iter().map(|&(mp, ap)| mp * l2.powf(ap)).sum();
            let exact_s12 = (tau1 - tau2) / (l1 + l2);
            assert!(
                (r_og.cauchy_stress_mpa[3] - exact_s12).abs() < 1e-8,
                "Ogden shear stress mismatch: got {}, exact {exact_s12}",
                r_og.cauchy_stress_mpa[3]
            );

            // Ogden equivalence to Mooney-Rivlin when terms = [(2*c10, 2), (-2*c01, -2)].
            let og_mr = HyperelasticModel::Ogden {
                terms: vec![(2.0 * c10, 2.0), (-2.0 * c01, -2.0)],
                kappa_mpa: kappa,
            };
            let r_og_mr = evaluate_hyperelastic(&og_mr, &f_sh)?;
            for k in 0..6 {
                assert!(
                    (r_og_mr.cauchy_stress_mpa[k] - r_mr.cauchy_stress_mpa[k]).abs() < 1e-8,
                    "Ogden-MR equivalence failed on component {k}"
                );
            }
        }

        // 3. Consistent material tangent C_4 checked against central finite differences (< 1e-6)
        // on a general 3D compressible deformation with shear + volumetric change.
        let f_gen = [[1.18, 0.14, -0.06], [0.05, 0.94, 0.11], [-0.03, 0.07, 1.09]];
        // Also test at identity F = I to verify coalescent-eigenvalue L'Hopital branch in Ogden.
        let f_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        for f_case in [&f_gen, &f_id] {
            for model in [&nh, &mr, &og] {
                let resp = evaluate_hyperelastic(model, f_case)?;
                let c_fd = finite_diff_material_tangent(model, f_case, 1e-6)?;
                let mut max_err = 0.0_f64;
                let mut max_norm = 0.0_f64;
                for p in 0..6 {
                    for q in 0..6 {
                        let diff = (resp.material_tangent_mpa[p][q] - c_fd[p][q]).abs();
                        max_err = max_err.max(diff);
                        max_norm = max_norm.max(resp.material_tangent_mpa[p][q].abs());
                        // Check symmetry of both material and spatial tangents.
                        assert!(
                            (resp.material_tangent_mpa[p][q] - resp.material_tangent_mpa[q][p])
                                .abs()
                                < 1e-10
                        );
                        assert!(
                            (resp.spatial_tangent_mpa[p][q] - resp.spatial_tangent_mpa[q][p]).abs()
                                < 1e-10
                        );
                    }
                }
                let rel_err = max_err / max_norm.max(1.0);
                assert!(
                    rel_err < 1e-6,
                    "tangent FD mismatch for {model:?}: rel_err={rel_err:.3e} (max_err={max_err:.3e})"
                );
            }
        }

        Ok(())
    }
}
