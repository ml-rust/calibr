//! Error types and shared geometric helpers for CNC CAM operations.

use thiserror::Error;

/// Errors returned during toolpath generation, dexel stock simulation, gouge checking, and
/// G-code post-processing.
#[derive(Debug, Error)]
pub enum CamError {
    /// Caller supplied an invalid tool, stock, coordinate system, or machining parameter.
    #[error("invalid CAM parameter: {0}")]
    InvalidParameter(String),

    /// Input profile, mesh, or B-Rep geometry is degenerate, empty, or invalid for machining.
    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    /// Toolpath generation could not produce a valid cutting path.
    #[error("toolpath generation error: {0}")]
    Toolpath(String),

    /// Dexel stock simulation or gouge verification failed.
    #[error("dexel simulation error: {0}")]
    Simulation(String),

    /// G-code post-processing or syntax checking failed.
    #[error("post-processor error: {0}")]
    PostProcess(String),

    /// Underlying B-Rep geometry kernel error.
    #[error("B-Rep error: {0}")]
    Brep(#[from] cadr::brep::BrepError),

    /// Underlying tensor runtime error.
    #[error("tensor runtime error: {0}")]
    Numr(#[from] numr::error::Error),
}

pub(crate) fn check_finite(value: f64, label: &str) -> Result<f64, CamError> {
    if !value.is_finite() {
        return Err(CamError::InvalidParameter(format!(
            "{label} must be finite, got {value}"
        )));
    }
    Ok(value)
}

pub(crate) fn check_positive(value: f64, label: &str) -> Result<f64, CamError> {
    check_finite(value, label)?;
    if value <= 0.0 {
        return Err(CamError::InvalidParameter(format!(
            "{label} must be > 0, got {value}"
        )));
    }
    Ok(value)
}

pub(crate) fn check_non_negative(value: f64, label: &str) -> Result<f64, CamError> {
    check_finite(value, label)?;
    if value < 0.0 {
        return Err(CamError::InvalidParameter(format!(
            "{label} must be >= 0, got {value}"
        )));
    }
    Ok(value)
}

pub(crate) fn check_vec3_finite(v: [f64; 3], label: &str) -> Result<[f64; 3], CamError> {
    for (idx, val) in v.iter().enumerate() {
        if !val.is_finite() {
            return Err(CamError::InvalidParameter(format!(
                "{label}[{idx}] must be finite, got {val}"
            )));
        }
    }
    Ok(v)
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], CamError> {
    check_vec3_finite(v, label)?;
    let n = norm3(v);
    if n <= 1.0e-12 {
        return Err(CamError::InvalidParameter(format!(
            "{label} must be non-zero"
        )));
    }
    Ok(scale3(v, n.recip()))
}
