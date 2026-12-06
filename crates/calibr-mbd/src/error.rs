//! Error types and small 3D rigid-body math utilities for `calibr-mbd`.

use thiserror::Error;

/// Errors returned by multi-body dynamics simulation and storyboard generation.
#[derive(Debug, Error)]
pub enum MbdError {
    /// Caller supplied an invalid body, joint, time-step, or storyboard parameter.
    #[error("invalid MBD parameter: {0}")]
    InvalidParameter(String),

    /// Constrained Newton-Euler DAE matrix is singular or ill-conditioned.
    #[error("singular MBD system: {0}")]
    SingularSystem(String),

    /// Underlying `SE(3)` assembly transform error.
    #[error("assembly transform error: {0}")]
    Assembly(#[from] calibr_assembly::AssemblyError),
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
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], MbdError> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(MbdError::InvalidParameter(format!(
            "{label} contains non-finite component"
        )));
    }
    let len = norm3(v);
    if len <= 1e-15 {
        return Err(MbdError::InvalidParameter(format!(
            "{label} must be non-zero"
        )));
    }
    Ok(scale3(v, len.recip()))
}

pub(crate) fn orthonormal_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_raw = cross3(axis, ref_v);
    let u = scale3(u_raw, norm3(u_raw).recip());
    let v = cross3(axis, u);
    (u, v)
}

#[inline]
pub(crate) fn mul_mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub(crate) fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub(crate) fn transpose3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
pub(crate) fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

pub(crate) fn orthonormalize_rot(r: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], MbdError> {
    let c0 = [r[0][0], r[1][0], r[2][0]];
    let c1 = [r[0][1], r[1][1], r[2][1]];
    let u0 = normalize3(c0, "rotation matrix column 0")?;
    let c1_orth = sub3(c1, scale3(u0, dot3(u0, c1)));
    let u1 = normalize3(c1_orth, "rotation matrix column 1")?;
    let u2 = cross3(u0, u1);
    Ok([
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ])
}

/// Solves a small dense linear system `A x = b` via Gaussian elimination with partial pivoting.
pub(crate) fn solve_dense_linear_system(
    a_in: &[f64],
    b_in: &[f64],
    n: usize,
) -> Result<Vec<f64>, MbdError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-14 {
            return Err(MbdError::SingularSystem(format!(
                "zero or non-finite pivot ({pivot_abs:.3e}) at row {k}"
            )));
        }
        if pivot_row != k {
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
            b.swap(k, pivot_row);
        }
        let inv_piv = a[k * n + k].recip();
        for r in (k + 1)..n {
            let factor = a[r * n + k] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            a[r * n + k] = 0.0;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
            b[r] -= factor * b[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r * n + c] * x[c];
        }
        x[r] = sum / a[r * n + r];
        if !x[r].is_finite() {
            return Err(MbdError::SingularSystem(format!(
                "non-finite solution entry at index {r}"
            )));
        }
    }
    Ok(x)
}
