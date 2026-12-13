//! Error types and shared numeric tensor helpers for simulation modules.

use std::sync::atomic::{AtomicBool, Ordering};

use numr::algorithm::iterative::{CgOptions, IterativeSolvers, PreconditionerType};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::sparse::CsrData;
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

    /// Simulation study was cancelled via its cancellation token.
    #[error("simulation cancelled")]
    Cancelled,
}

pub(crate) fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), SimError> {
    if let Some(flag) = cancel
        && flag.load(Ordering::Relaxed)
    {
        return Err(SimError::Cancelled);
    }
    Ok(())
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

/// Maximum free-DOF dimension solved by direct dense factorization before switching to sparse solvers.
pub(crate) const DIRECT_SOLVE_MAX_DOF: usize = 600;

/// Compressed Sparse Row (CSR) matrix storing `n_rows x n_cols` double-precision entries.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    /// Number of matrix rows.
    pub n_rows: usize,
    /// Number of matrix columns.
    pub n_cols: usize,
    /// Row pointer offsets of length `n_rows + 1`.
    pub row_ptr: Vec<usize>,
    /// Sorted column indices of length `nnz`.
    pub col_idx: Vec<usize>,
    /// Nonzero scalar entries of length `nnz`.
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Returns the number of stored nonzero entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Computes sparse matrix-vector product `y = A * x`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) -> Result<(), SimError> {
        if x.len() != self.n_cols || y.len() != self.n_rows {
            return Err(SimError::InvalidParameter(format!(
                "CSR matvec dimension mismatch: A={}x{}, x={}, y={}",
                self.n_rows,
                self.n_cols,
                x.len(),
                y.len()
            )));
        }
        for (i, y_slot) in y.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            for idx in start..end {
                sum += self.values[idx] * x[self.col_idx[idx]];
            }
            *y_slot = sum;
        }
        Ok(())
    }

    /// Extracts the main diagonal of a square CSR matrix.
    #[must_use]
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.n_rows.min(self.n_cols);
        let mut diag = vec![0.0_f64; n];
        for (i, d_slot) in diag.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            if let Ok(rel) = self.col_idx[start..end].binary_search(&i) {
                *d_slot = self.values[start + rel];
            }
        }
        diag
    }

    /// Expands this CSR matrix into a row-major dense buffer (for small reduced eigenproblems).
    #[must_use]
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0_f64; self.n_rows * self.n_cols];
        for i in 0..self.n_rows {
            let row_off = i * self.n_cols;
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                dense[row_off + self.col_idx[idx]] = self.values[idx];
            }
        }
        dense
    }

    /// Extracts the principal submatrix `A[free_dofs, free_dofs]` in `O(nnz)` time and memory.
    pub(crate) fn extract_principal_submatrix(
        &self,
        free_dofs: &[usize],
        global_to_free: &[Option<usize>],
    ) -> Self {
        let nf = free_dofs.len();
        let mut row_ptr = Vec::with_capacity(nf + 1);
        let mut col_idx = Vec::with_capacity(self.values.len());
        let mut values = Vec::with_capacity(self.values.len());
        row_ptr.push(0);

        for &g_row in free_dofs {
            let start = self.row_ptr[g_row];
            let end = self.row_ptr[g_row + 1];
            for idx in start..end {
                if let Some(f_col) = global_to_free[self.col_idx[idx]] {
                    col_idx.push(f_col);
                    values.push(self.values[idx]);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            n_rows: nf,
            n_cols: nf,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Subtracts `K_fc * u_c` from `rhs` in `O(nnz)` time using a full-DOF vector `full_u_c`
    /// that is zero on free DOFs and equals prescribed values on constrained DOFs.
    pub(crate) fn subtract_constrained_rhs(
        &self,
        free_dofs: &[usize],
        full_u_c: &[f64],
        rhs: &mut [f64],
    ) {
        for (&g_row, rhs_slot) in free_dofs.iter().zip(rhs.iter_mut()) {
            let start = self.row_ptr[g_row];
            let end = self.row_ptr[g_row + 1];
            let mut shift = 0.0_f64;
            for idx in start..end {
                let c = self.col_idx[idx];
                let uc = full_u_c[c];
                if uc != 0.0 {
                    shift += self.values[idx] * uc;
                }
            }
            *rhs_slot -= shift;
        }
    }

    /// Symmetrically equilibrates a positive-diagonal matrix to unit diagonal: `A_hat = D A D`.
    pub(crate) fn equilibrate_symmetric(&self) -> Result<(Self, Vec<f64>), SimError> {
        let n = self.n_rows;
        if n != self.n_cols {
            return Err(SimError::InvalidParameter(format!(
                "equilibration requires square CSR matrix, got {}x{}",
                self.n_rows, self.n_cols
            )));
        }
        let diag = self.diagonal();
        let mut inv_sqrt_d = Vec::with_capacity(n);
        for (i, &d) in diag.iter().enumerate() {
            if !d.is_finite() || d <= 0.0 {
                return Err(SimError::Solver(format!(
                    "system stiffness matrix has non-positive diagonal {d} at DOF {i}"
                )));
            }
            inv_sqrt_d.push(d.sqrt().recip());
        }

        let scaled = self.scale_symmetric_with(&inv_sqrt_d)?;
        Ok((scaled, inv_sqrt_d))
    }

    /// Applies symmetric diagonal scaling `D * self * D` using precomputed `inv_sqrt_d`.
    pub(crate) fn scale_symmetric_with(&self, inv_sqrt_d: &[f64]) -> Result<Self, SimError> {
        if inv_sqrt_d.len() != self.n_rows || self.n_rows != self.n_cols {
            return Err(SimError::InvalidParameter(format!(
                "symmetric scaling dimension mismatch: A={}x{}, d={}",
                self.n_rows,
                self.n_cols,
                inv_sqrt_d.len()
            )));
        }
        let mut values = Vec::with_capacity(self.values.len());
        for (i, &di) in inv_sqrt_d.iter().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                values.push(di * self.values[idx] * inv_sqrt_d[self.col_idx[idx]]);
            }
        }
        Ok(Self {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values,
        })
    }

    /// Uploads this CSR matrix to a device-resident `numr::sparse::CsrData<R>` tensor triplet.
    pub(crate) fn to_numr_csr<R: Runtime<DType = DType>>(
        &self,
        dtype: DType,
        device: &R::Device,
    ) -> Result<CsrData<R>, SimError> {
        check_float_dtype::<R>(dtype)?;
        if self.values.is_empty() {
            return Ok(CsrData::<R>::empty(
                [self.n_rows, self.n_cols],
                dtype,
                device,
            )?);
        }
        let row_ptrs_i64: Vec<i64> = self
            .row_ptr
            .iter()
            .map(|&v| i64::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| SimError::Solver("CSR row pointer overflows i64".to_string()))?;
        let col_idx_i64: Vec<i64> = self
            .col_idx
            .iter()
            .map(|&v| i64::try_from(v))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| SimError::Solver("CSR column index overflows i64".to_string()))?;
        let row_ptrs_t = Tensor::<R>::from_slice(&row_ptrs_i64, &[row_ptrs_i64.len()], device)?;
        let col_idx_t = Tensor::<R>::from_slice(&col_idx_i64, &[col_idx_i64.len()], device)?;
        let vals_t = tensor_from_f64::<R>(&self.values, &[self.values.len()], dtype, device)?;
        Ok(CsrData::<R>::new(
            row_ptrs_t,
            col_idx_t,
            vals_t,
            [self.n_rows, self.n_cols],
        )?)
    }
}

/// Deterministic row-bucketed sparse triplet accumulator producing a sorted [`CsrMatrix`].
pub(crate) struct CsrBuilder {
    n_rows: usize,
    n_cols: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl CsrBuilder {
    pub(crate) fn new(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            rows: vec![Vec::new(); n_rows],
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 {
            self.rows[row].push((col, val));
        }
    }

    pub(crate) fn build(self) -> CsrMatrix {
        let mut row_ptr = Vec::with_capacity(self.n_rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);

        for (r, mut entries) in self.rows.into_iter().enumerate() {
            entries.sort_by_key(|&(c, _)| c);
            let mut iter = entries.into_iter();
            if let Some((mut cur_col, mut cur_val)) = iter.next() {
                for (c, v) in iter {
                    if c == cur_col {
                        cur_val += v;
                    } else {
                        if cur_val != 0.0 || cur_col == r {
                            col_idx.push(cur_col);
                            values.push(cur_val);
                        }
                        cur_col = c;
                        cur_val = v;
                    }
                }
                if cur_val != 0.0 || cur_col == r {
                    col_idx.push(cur_col);
                    values.push(cur_val);
                }
            }
            row_ptr.push(col_idx.len());
        }

        CsrMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            row_ptr,
            col_idx,
            values,
        }
    }
}

type EquilibratedSpd = (CsrMatrix, Vec<f64>, Vec<f64>, f64);

fn prepare_equilibrated_spd(
    a_csr: &CsrMatrix,
    rhs: &[f64],
) -> Result<Option<EquilibratedSpd>, SimError> {
    let n = a_csr.n_rows;
    if n == 0 {
        return Ok(None);
    }
    if a_csr.n_cols != n || rhs.len() != n {
        return Err(SimError::InvalidParameter(format!(
            "sparse linear system dimension mismatch: A={}x{}, b={}",
            a_csr.n_rows,
            a_csr.n_cols,
            rhs.len()
        )));
    }

    let (a_hat, inv_sqrt_d) = a_csr.equilibrate_symmetric()?;
    let b_hat: Vec<f64> = rhs
        .iter()
        .zip(inv_sqrt_d.iter())
        .map(|(&bi, &di)| bi * di)
        .collect();
    let b_norm = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !b_norm.is_finite() {
        return Err(SimError::Solver(
            "equilibrated right-hand side contains non-finite entries".to_string(),
        ));
    }
    if b_norm == 0.0 {
        return Ok(None);
    }

    Ok(Some((a_hat, inv_sqrt_d, b_hat, b_norm)))
}

fn residual_into(
    a_hat: &CsrMatrix,
    b_hat: &[f64],
    y: &[f64],
    ay: &mut [f64],
    r_hat: &mut [f64],
) -> Result<f64, SimError> {
    a_hat.matvec(y, ay)?;
    let mut r_sq = 0.0_f64;
    for i in 0..b_hat.len() {
        let diff = b_hat[i] - ay[i];
        r_hat[i] = diff;
        r_sq += diff * diff;
    }
    Ok(r_sq.sqrt())
}

/// Solves a symmetric positive definite sparse CSR linear system `A x = b` via symmetric Jacobi
/// equilibration (`D A D`), using direct factorization only for small systems (`n <= 600`) and
/// device-resident `numr::IterativeSolvers::cg` on `CsrData<R>` (with `f64` defect-correction
/// refinement for `DType::F32`) for all larger systems.
pub(crate) fn solve_spd_csr_numr<R>(
    client: &R::Client,
    a_csr: &CsrMatrix,
    rhs: &[f64],
    dtype: DType,
) -> Result<Vec<f64>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_spd_csr_numr_cancellable::<R>(client, a_csr, rhs, dtype, None)
}

pub(crate) fn solve_spd_csr_numr_cancellable<R>(
    client: &R::Client,
    a_csr: &CsrMatrix,
    rhs: &[f64],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    let n = a_csr.n_rows;
    let Some((a_hat, inv_sqrt_d, b_hat, b_norm)) = prepare_equilibrated_spd(a_csr, rhs)? else {
        return Ok(vec![0.0_f64; n]);
    };

    let device = client.device();
    let mut y = if n <= DIRECT_SOLVE_MAX_DOF {
        let a_dense = a_hat.to_dense();
        let a_t = tensor_from_f64::<R>(&a_dense, &[n, n], dtype, device)?;
        let b_t = tensor_from_f64::<R>(&b_hat, &[n, 1], dtype, device)?;
        let a_contig = a_t.contiguous()?;
        let x_t = client.solve(&a_contig, &b_t.contiguous()?)?;
        let mut y_init = tensor_to_f64(&x_t)?;

        if dtype != DType::F64 {
            let chol_opt = client
                .cholesky_decompose(&a_contig)
                .ok()
                .map(|chol| -> Result<_, SimError> {
                    let l = chol.l.contiguous()?;
                    let u = l.t()?.contiguous()?;
                    Ok((l, u))
                })
                .transpose()?;
            let mut ay = vec![0.0_f64; n];
            let mut r_hat = vec![0.0_f64; n];
            for _ in 0..10 {
                check_cancelled(cancel)?;
                let r_norm = residual_into(&a_hat, &b_hat, &y_init, &mut ay, &mut r_hat)?;
                if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                    break;
                }
                let r_t = tensor_from_f64::<R>(&r_hat, &[n, 1], dtype, device)?;
                let dy = if let Some((ref l, ref u)) = chol_opt {
                    let z = client.solve_triangular_lower(l, &r_t.contiguous()?, false)?;
                    let dy_t = client.solve_triangular_upper(u, &z.contiguous()?)?;
                    tensor_to_f64(&dy_t)?
                } else {
                    let dy_t = client.solve(&a_contig, &r_t.contiguous()?)?;
                    tensor_to_f64(&dy_t)?
                };
                if dy.iter().any(|v| !v.is_finite()) {
                    break;
                }
                for (yi, dyi) in y_init.iter_mut().zip(dy.iter()) {
                    *yi += *dyi;
                }
            }
        }
        y_init
    } else {
        let a_hat_csr = a_hat.to_numr_csr::<R>(dtype, device)?;
        let mut y_pcg = solve_pcg_csr_numr::<R>(client, &a_hat, &a_hat_csr, &b_hat, dtype, cancel)?;
        if dtype != DType::F64 {
            let mut ay = vec![0.0_f64; n];
            let mut r_hat = vec![0.0_f64; n];
            let mut r_scaled = vec![0.0_f64; n];
            let mut prev_r_norm = f64::INFINITY;
            for _ in 0..16 {
                check_cancelled(cancel)?;
                let r_norm = residual_into(&a_hat, &b_hat, &y_pcg, &mut ay, &mut r_hat)?;
                if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                    break;
                }
                if r_norm >= prev_r_norm * 0.99 {
                    break;
                }
                prev_r_norm = r_norm;
                let inv_r = r_norm.recip();
                for (dst, &src) in r_scaled.iter_mut().zip(r_hat.iter()) {
                    *dst = src * inv_r;
                }
                let dy_scaled =
                    solve_pcg_csr_numr::<R>(client, &a_hat, &a_hat_csr, &r_scaled, dtype, cancel)?;
                if dy_scaled.iter().any(|v| !v.is_finite()) {
                    break;
                }
                for (yi, &dyi) in y_pcg.iter_mut().zip(dy_scaled.iter()) {
                    *yi += r_norm * dyi;
                }
            }
        }
        y_pcg
    };

    check_finite_slice(&y, "equilibrated solution")?;
    for (yi, &di) in y.iter_mut().zip(inv_sqrt_d.iter()) {
        *yi *= di;
    }
    check_finite_slice(&y, "unscaled solution")?;
    Ok(y)
}

/// Solves `A x_k = b_k` for multiple right-hand sides `rhs_list` sharing a single symmetric
/// equilibration, dense factorization (when `n <= DIRECT_SOLVE_MAX_DOF`), or device-resident CSR
/// handle (when `n > DIRECT_SOLVE_MAX_DOF`).
pub(crate) fn solve_spd_csr_multi_rhs_numr<R>(
    client: &R::Client,
    a_csr: &CsrMatrix,
    rhs_list: &[Vec<f64>],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Vec<f64>>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    check_float_dtype::<R>(dtype)?;
    if rhs_list.is_empty() {
        return Ok(Vec::new());
    }
    let n = a_csr.n_rows;
    if a_csr.n_cols != n {
        return Err(SimError::InvalidParameter(format!(
            "sparse linear system must be square, got {}x{}",
            a_csr.n_rows, a_csr.n_cols
        )));
    }
    for (k, rhs) in rhs_list.iter().enumerate() {
        if rhs.len() != n {
            return Err(SimError::InvalidParameter(format!(
                "RHS {k} length ({}) does not match matrix dimension ({n})",
                rhs.len()
            )));
        }
    }
    if n == 0 {
        return Ok(vec![Vec::new(); rhs_list.len()]);
    }

    let (a_hat, inv_sqrt_d) = a_csr.equilibrate_symmetric()?;
    let device = client.device();
    let mut b_hats = Vec::with_capacity(rhs_list.len());
    let mut b_norms = Vec::with_capacity(rhs_list.len());
    for rhs in rhs_list {
        let b_hat: Vec<f64> = rhs
            .iter()
            .zip(inv_sqrt_d.iter())
            .map(|(&bi, &di)| bi * di)
            .collect();
        let b_norm = b_hat.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !b_norm.is_finite() {
            return Err(SimError::Solver(
                "equilibrated right-hand side contains non-finite entries".to_string(),
            ));
        }
        b_norms.push(b_norm);
        b_hats.push(b_hat);
    }

    let mut solutions = Vec::with_capacity(rhs_list.len());
    if n <= DIRECT_SOLVE_MAX_DOF {
        let a_dense = a_hat.to_dense();
        let a_t = tensor_from_f64::<R>(&a_dense, &[n, n], dtype, device)?;
        let a_contig = a_t.contiguous()?;

        // Assemble [n, k] RHS matrix in row-major order for a single direct multi-RHS solve.
        let k_rhs = rhs_list.len();
        let mut b_mat = vec![0.0_f64; n * k_rhs];
        for (col, b_hat) in b_hats.iter().enumerate() {
            for row in 0..n {
                b_mat[row * k_rhs + col] = b_hat[row];
            }
        }
        let b_t = tensor_from_f64::<R>(&b_mat, &[n, k_rhs], dtype, device)?;
        let x_t = client.solve(&a_contig, &b_t.contiguous()?)?;
        let x_flat = tensor_to_f64(&x_t)?;

        let chol_opt = if dtype != DType::F64 {
            client
                .cholesky_decompose(&a_contig)
                .ok()
                .map(|chol| -> Result<_, SimError> {
                    let l = chol.l.contiguous()?;
                    let u = l.t()?.contiguous()?;
                    Ok((l, u))
                })
                .transpose()?
        } else {
            None
        };

        for (col, (b_hat, &b_norm)) in b_hats.iter().zip(b_norms.iter()).enumerate() {
            if b_norm == 0.0 {
                solutions.push(vec![0.0_f64; n]);
                continue;
            }
            let mut y: Vec<f64> = (0..n).map(|row| x_flat[row * k_rhs + col]).collect();
            if dtype != DType::F64 {
                let mut ay = vec![0.0_f64; n];
                let mut r_hat = vec![0.0_f64; n];
                for _ in 0..10 {
                    check_cancelled(cancel)?;
                    let r_norm = residual_into(&a_hat, b_hat, &y, &mut ay, &mut r_hat)?;
                    if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                        break;
                    }
                    let r_t = tensor_from_f64::<R>(&r_hat, &[n, 1], dtype, device)?;
                    let dy = if let Some((ref l, ref u)) = chol_opt {
                        let z = client.solve_triangular_lower(l, &r_t.contiguous()?, false)?;
                        let dy_t = client.solve_triangular_upper(u, &z.contiguous()?)?;
                        tensor_to_f64(&dy_t)?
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
            check_finite_slice(&y, "equilibrated multi-RHS solution")?;
            for (yi, &di) in y.iter_mut().zip(inv_sqrt_d.iter()) {
                *yi *= di;
            }
            check_finite_slice(&y, "unscaled multi-RHS solution")?;
            solutions.push(y);
        }
    } else {
        let a_hat_csr = a_hat.to_numr_csr::<R>(dtype, device)?;
        for (b_hat, &b_norm) in b_hats.iter().zip(b_norms.iter()) {
            if b_norm == 0.0 {
                solutions.push(vec![0.0_f64; n]);
                continue;
            }
            let mut y = solve_pcg_csr_numr::<R>(client, &a_hat, &a_hat_csr, b_hat, dtype, cancel)?;
            if dtype != DType::F64 {
                let mut ay = vec![0.0_f64; n];
                let mut r_hat = vec![0.0_f64; n];
                let mut r_scaled = vec![0.0_f64; n];
                let mut prev_r_norm = f64::INFINITY;
                for _ in 0..16 {
                    check_cancelled(cancel)?;
                    let r_norm = residual_into(&a_hat, b_hat, &y, &mut ay, &mut r_hat)?;
                    if !r_norm.is_finite() || r_norm <= 1e-6 * b_norm {
                        break;
                    }
                    if r_norm >= prev_r_norm * 0.99 {
                        break;
                    }
                    prev_r_norm = r_norm;
                    let inv_r = r_norm.recip();
                    for (dst, &src) in r_scaled.iter_mut().zip(r_hat.iter()) {
                        *dst = src * inv_r;
                    }
                    let dy_scaled = solve_pcg_csr_numr::<R>(
                        client, &a_hat, &a_hat_csr, &r_scaled, dtype, cancel,
                    )?;
                    if dy_scaled.iter().any(|v| !v.is_finite()) {
                        break;
                    }
                    for (yi, &dyi) in y.iter_mut().zip(dy_scaled.iter()) {
                        *yi += r_norm * dyi;
                    }
                }
            }
            check_finite_slice(&y, "equilibrated multi-RHS solution")?;
            for (yi, &di) in y.iter_mut().zip(inv_sqrt_d.iter()) {
                *yi *= di;
            }
            check_finite_slice(&y, "unscaled multi-RHS solution")?;
            solutions.push(y);
        }
    }
    Ok(solutions)
}

fn solve_pcg_csr_numr<R>(
    client: &R::Client,
    a_hat: &CsrMatrix,
    a_hat_csr: &CsrData<R>,
    b_hat: &[f64],
    dtype: DType,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f64>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_cancelled(cancel)?;
    let n = a_hat.n_rows;
    let b_sq: f64 = b_hat.iter().map(|v| v * v).sum();
    if b_sq == 0.0 {
        return Ok(vec![0.0_f64; n]);
    }
    if !b_sq.is_finite() {
        return Err(SimError::Solver(
            "CSR PCG received non-finite right-hand side norm".to_string(),
        ));
    }

    let device = client.device();
    let b_t = tensor_from_f64::<R>(b_hat, &[n], dtype, device)?;
    let (rtol, atol, max_iter) = match dtype {
        DType::F64 => (1e-11, 1e-15, (n * 3).clamp(1500, 12_000)),
        _ => (1e-3, 1e-7, n.clamp(400, 1500)),
    };

    let target_tol_sq = if dtype == DType::F64 { 1e-12 } else { 0.25 };
    let mut best_x: Option<Vec<f64>> = None;
    let mut best_res_sq = f64::INFINITY;
    let mut ap_host = vec![0.0_f64; n];

    for preconditioner in [PreconditionerType::Ic0, PreconditionerType::Jacobi] {
        check_cancelled(cancel)?;
        let opts = CgOptions {
            max_iter,
            rtol,
            atol,
            preconditioner,
        };
        let Ok(res) = client.cg(a_hat_csr, &b_t, None, opts) else {
            continue;
        };
        let x_host = tensor_to_f64(&res.solution)?;
        if x_host.iter().any(|v| !v.is_finite()) {
            continue;
        }
        a_hat.matvec(&x_host, &mut ap_host)?;
        let true_sq: f64 = b_hat
            .iter()
            .zip(ap_host.iter())
            .map(|(&bi, &axi)| (bi - axi) * (bi - axi))
            .sum();
        if res.converged && true_sq.is_finite() && true_sq <= b_sq * target_tol_sq {
            return Ok(x_host);
        }
        if true_sq.is_finite() && true_sq < best_res_sq {
            best_res_sq = true_sq;
            best_x = Some(x_host);
        }
    }

    if best_res_sq.is_finite()
        && best_res_sq <= b_sq * target_tol_sq
        && let Some(x_host) = best_x
    {
        return Ok(x_host);
    }

    if n <= 2_400 {
        let a_dense = a_hat.to_dense();
        let a_t = tensor_from_f64::<R>(&a_dense, &[n, n], dtype, device)?;
        let b_col = tensor_from_f64::<R>(b_hat, &[n, 1], dtype, device)?;
        let x_t = client.solve(&a_t.contiguous()?, &b_col.contiguous()?)?;
        tensor_to_f64(&x_t)
    } else {
        Err(SimError::Solver(format!(
            "CSR PCG failed to converge within {max_iter} iterations (rel_res={:.3e})",
            (best_res_sq / b_sq.max(1e-30)).sqrt()
        )))
    }
}
