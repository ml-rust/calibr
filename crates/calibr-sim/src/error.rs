//! Error types and shared numeric tensor helpers for simulation modules.

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ReduceOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use thiserror::Error;

/// Errors returned during meshing, FEA solving, DFM checking, export, and tolerance analysis.
#[derive(Debug, Error)]
pub enum SimError {
    /// Input solid is not watertight or failed manifold checks.
    #[error("non-watertight solid: {0}")]
    NonWatertight(String),

    /// Solver failed to converge or encountered a singular or indefinite system matrix.
    #[error("solver error: {0}")]
    Solver(String),

    /// Caller supplied an invalid mesh, material, load, or boundary condition parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Generated or supplied finite-element mesh failed geometric quality checks.
    #[error("mesh quality error: {0}")]
    MeshQuality(String),

    /// Automated FEA defeaturing failed on parametric document or configuration.
    #[error("defeature error: {0}")]
    Defeature(String),

    /// Analyst mesh or input deck serialization failed.
    #[error("export error: {0}")]
    Export(String),

    /// Design-for-manufacturing rule evaluation failed.
    #[error("DFM error: {0}")]
    Dfm(String),

    /// Requested tensor floating-point dtype is unsupported on the active runtime.
    #[error("unsupported tensor dtype: {0}")]
    UnsupportedDType(DType),

    /// Underlying finite-element kernel error.
    #[error("FEM error: {0}")]
    Femr(#[from] femr::FemrError),

    /// Underlying B-Rep geometry kernel error.
    #[error("B-Rep error: {0}")]
    Brep(#[from] cadr::brep::BrepError),

    /// Underlying parametric CST model error.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),

    /// Underlying tensor runtime error.
    #[error("tensor runtime error: {0}")]
    Numr(#[from] numr::error::Error),
}

impl From<cadr::predicates::PredicateError> for SimError {
    fn from(err: cadr::predicates::PredicateError) -> Self {
        Self::Brep(cadr::brep::BrepError::from(err))
    }
}

pub(crate) fn check_float_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<(), SimError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(SimError::UnsupportedDType(dtype));
    }
    Ok(())
}

pub(crate) fn check_finite_slice(values: &[f64], label: &str) -> Result<(), SimError> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SimError::Solver(format!(
                "{label} contains non-finite value {v} at index {idx}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn tensor_from_f64<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, SimError> {
    check_float_dtype::<R>(dtype)?;
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let casted: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&casted, shape, device)?)
        }
        other => Err(SimError::UnsupportedDType(other)),
    }
}

pub(crate) fn tensor_to_f64<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
) -> Result<Vec<f64>, SimError> {
    let contig = tensor.contiguous()?;
    match contig.dtype() {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(SimError::UnsupportedDType(other)),
    }
}

pub(crate) fn tensor_scalar_f64<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
) -> Result<f64, SimError> {
    let vals = tensor_to_f64(tensor)?;
    vals.first()
        .copied()
        .ok_or_else(|| SimError::Solver("expected scalar tensor with 1 value".to_string()))
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn norm_sq3(a: [f64; 3]) -> f64 {
    dot3(a, a)
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    norm_sq3(a).sqrt()
}

pub(crate) fn invert_jac_3x3_t(jac: [[f64; 3]; 3]) -> (f64, Option<[[f64; 3]; 3]>) {
    let c0 = [
        jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1],
        jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2],
        jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0],
    ];
    let det = jac[0][0] * c0[0] + jac[0][1] * c0[1] + jac[0][2] * c0[2];
    if !det.is_finite() || det.abs() <= 1e-30 {
        return (det, None);
    }
    let inv_det = det.recip();
    let inv_jac_t = [
        [c0[0] * inv_det, c0[1] * inv_det, c0[2] * inv_det],
        [
            (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) * inv_det,
            (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) * inv_det,
            (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) * inv_det,
        ],
        [
            (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) * inv_det,
            (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) * inv_det,
            (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) * inv_det,
        ],
    ];
    (det, Some(inv_jac_t))
}

pub(crate) fn solid_angle_winding(
    p: [f64; 3],
    pts: &[[f64; 3]],
    tris: impl IntoIterator<Item = [usize; 3]>,
) -> f64 {
    let mut omega_sum = 0.0_f64;
    for [i0, i1, i2] in tris {
        let a = sub3(pts[i0], p);
        let b = sub3(pts[i1], p);
        let c = sub3(pts[i2], p);
        let la = norm3(a);
        let lb = norm3(b);
        let lc = norm3(c);
        if la <= 1e-12 || lb <= 1e-12 || lc <= 1e-12 {
            return 1.0;
        }
        let num = dot3(a, cross3(b, c));
        let den = la * lb * lc + dot3(a, b) * lc + dot3(b, c) * la + dot3(c, a) * lb;
        omega_sum += 2.0 * num.atan2(den);
    }
    omega_sum / (4.0 * std::f64::consts::PI)
}

pub(crate) fn point_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return norm_sq3(ap);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return norm_sq3(bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return norm_sq3(sub3(p, add3(a, scale3(ab, v))));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return norm_sq3(cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return norm_sq3(sub3(p, add3(a, scale3(ac, w))));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return norm_sq3(sub3(p, add3(b, scale3(sub3(c, b), w))));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let closest = add3(a, add3(scale3(ab, v), scale3(ac, w)));
    norm_sq3(sub3(p, closest))
}

pub(crate) fn dot_tensor<R>(
    client: &R::Client,
    a: &Tensor<R>,
    b: &Tensor<R>,
) -> Result<f64, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R>,
{
    let prod = client.mul(a, b)?;
    let sum_t = client.sum(&prod, &[0, 1], false)?;
    tensor_scalar_f64(&sum_t)
}

/// Solves a symmetric positive definite linear system `A x = b` via symmetric Jacobi
/// equilibration (`D A D`) using direct LU for moderate sizes and matrix-vector CG on
/// `numr::Tensor<R>` for larger systems.
pub(crate) fn solve_spd_jacobi_numr<R>(
    client: &R::Client,
    a_mat: &[f64],
    rhs: &[f64],
    n: usize,
    dtype: DType,
) -> Result<Vec<f64>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    check_float_dtype::<R>(dtype)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if a_mat.len() != n * n || rhs.len() != n {
        return Err(SimError::InvalidParameter(format!(
            "linear system dimension mismatch: n={n}, A={}, b={}",
            a_mat.len(),
            rhs.len()
        )));
    }

    let mut inv_sqrt_d = Vec::with_capacity(n);
    for i in 0..n {
        let diag = a_mat[i * n + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SimError::Solver(format!(
                "system stiffness matrix has non-positive diagonal {diag} at DOF {i}"
            )));
        }
        inv_sqrt_d.push(diag.sqrt().recip());
    }

    let mut a_hat = vec![0.0_f64; n * n];
    let mut b_hat = vec![0.0_f64; n];
    for i in 0..n {
        let di = inv_sqrt_d[i];
        b_hat[i] = di * rhs[i];
        let row_off = i * n;
        for j in 0..n {
            a_hat[row_off + j] = di * a_mat[row_off + j] * inv_sqrt_d[j];
        }
    }

    let device = client.device();
    let a_t = tensor_from_f64::<R>(&a_hat, &[n, n], dtype, device)?;
    let b_t = tensor_from_f64::<R>(&b_hat, &[n, 1], dtype, device)?;

    // For moderate matrices, direct solve on equilibrated system is fast and immune to condition jump;
    // for larger systems, Jacobi-equilibrated CG leverages parallel matmul on numr::Runtime.
    let mut y = if n <= 1400 {
        let x_t = client.solve(&a_t.contiguous()?, &b_t.contiguous()?)?;
        tensor_to_f64(&x_t)?
    } else if let Some(cg_sol) = try_cg_solve_numr(client, &a_t, &b_t, n, dtype)? {
        cg_sol
    } else {
        let x_t = client.solve(&a_t.contiguous()?, &b_t.contiguous()?)?;
        tensor_to_f64(&x_t)?
    };

    // Mixed-precision iterative refinement for low-precision dtypes (e.g. F32) so ill-conditioned
    // quadratic stiffness matrices match analytical deflections and tight residuals.
    if dtype != DType::F64 {
        let b_norm = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm > 0.0 {
            let a_contig = a_t.contiguous()?;
            let chol_opt = (n <= 1400)
                .then(|| client.cholesky_decompose(&a_contig).ok())
                .flatten()
                .map(|chol| -> Result<_, SimError> {
                    let l = chol.l.contiguous()?;
                    let u = l.t()?.contiguous()?;
                    Ok((l, u))
                })
                .transpose()?;
            let mut r_hat = vec![0.0_f64; n];
            for _ in 0..10 {
                let mut r_sq = 0.0_f64;
                for (i, r_slot) in r_hat.iter_mut().enumerate() {
                    let row_off = i * n;
                    let mut ax = 0.0_f64;
                    for (j, &yj) in y.iter().enumerate() {
                        ax += a_hat[row_off + j] * yj;
                    }
                    let diff = b_hat[i] - ax;
                    *r_slot = diff;
                    r_sq += diff * diff;
                }
                let r_norm = r_sq.sqrt();
                if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                    break;
                }
                let r_t = tensor_from_f64::<R>(&r_hat, &[n, 1], dtype, device)?;
                let dy = if let Some((ref l, ref u)) = chol_opt {
                    let z = client.solve_triangular_lower(l, &r_t.contiguous()?, false)?;
                    let dy_t = client.solve_triangular_upper(u, &z.contiguous()?)?;
                    tensor_to_f64(&dy_t)?
                } else if n <= 1400 {
                    let dy_t = client.solve(&a_contig, &r_t.contiguous()?)?;
                    tensor_to_f64(&dy_t)?
                } else if let Some(cg_dy) = try_cg_solve_numr(client, &a_contig, &r_t, n, dtype)? {
                    cg_dy
                } else {
                    let dy_t = client.solve(&a_contig, &r_t.contiguous()?)?;
                    tensor_to_f64(&dy_t)?
                };
                if dy.iter().any(|v| !v.is_finite()) {
                    break;
                }
                for (yi, dyi) in y.iter_mut().zip(dy.iter()) {
                    *yi += *dyi;
                }
            }
        }
    }

    check_finite_slice(&y, "equilibrated solution")?;
    let x_out: Vec<f64> = y
        .iter()
        .zip(inv_sqrt_d.iter())
        .map(|(&yi, &di)| yi * di)
        .collect();
    check_finite_slice(&x_out, "unscaled solution")?;
    Ok(x_out)
}

fn try_cg_solve_numr<R>(
    client: &R::Client,
    a_t: &Tensor<R>,
    b_t: &Tensor<R>,
    n: usize,
    dtype: DType,
) -> Result<Option<Vec<f64>>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    let zeros = vec![0.0_f64; n];
    let mut x = tensor_from_f64::<R>(&zeros, &[n, 1], dtype, client.device())?;
    let mut r = b_t.clone();
    let mut p = r.clone();
    let r0_sq = dot_tensor(client, &r, &r)?;
    if r0_sq == 0.0 {
        return Ok(Some(zeros));
    }
    if !r0_sq.is_finite() {
        return Ok(None);
    }

    let rel_tol_sq = match dtype {
        DType::F64 => 1e-20,
        _ => 1e-10,
    };
    let target_sq = (r0_sq * rel_tol_sq).max(1e-30);
    let mut rz = r0_sq;
    let max_iters = n.clamp(500, 6000);
    let a_contig = a_t.contiguous()?;

    for _ in 0..max_iters {
        let ap = client.matmul(&a_contig, &p.contiguous()?)?;
        let pap = dot_tensor(client, &p, &ap)?;
        if !pap.is_finite() || pap <= 0.0 {
            return Ok(None);
        }
        let alpha = rz / pap;
        let alpha_p = client.mul_scalar(&p, alpha)?;
        x = client.add(&x, &alpha_p)?;
        let alpha_ap = client.mul_scalar(&ap, alpha)?;
        r = client.sub(&r, &alpha_ap)?;

        let rz_new = dot_tensor(client, &r, &r)?;
        if !rz_new.is_finite() {
            return Ok(None);
        }
        if rz_new <= target_sq {
            let ax = client.matmul(&a_contig, &x.contiguous()?)?;
            let true_r = client.sub(b_t, &ax)?;
            let true_sq = dot_tensor(client, &true_r, &true_r)?;
            if true_sq <= target_sq * 10.0 {
                return Ok(Some(tensor_to_f64(&x)?));
            }
            r = true_r;
            p = r.clone();
            rz = true_sq;
            continue;
        }
        let beta = rz_new / rz;
        let beta_p = client.mul_scalar(&p, beta)?;
        p = client.add(&r, &beta_p)?;
        rz = rz_new;
    }

    let ax = client.matmul(&a_contig, &x.contiguous()?)?;
    let true_r = client.sub(b_t, &ax)?;
    let true_sq = dot_tensor(client, &true_r, &true_r)?;
    if true_sq <= r0_sq * (if dtype == DType::F64 { 1e-12 } else { 1e-6 }) {
        Ok(Some(tensor_to_f64(&x)?))
    } else {
        Ok(None)
    }
}
