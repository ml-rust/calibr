//! Vectorized `numr` Monte Carlo tolerance simulation and exact analytical RSS stack-up.

use numr::dtype::DType;
use numr::ops::{
    BinaryOps, CompareOps, ConditionalOps, MatmulOps, RandomOps, ReduceOps, ScalarOps, ShapeOps,
    StatisticalOps, TensorOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use serde::{Deserialize, Serialize};

use crate::error::{SimError, check_float_dtype, tensor_from_f64, tensor_scalar_f64};

/// Statistical distribution family assigned to a stack-up dimension tolerance band.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DistributionKind {
    /// Gaussian distribution whose half-tolerance span equals `sigma_count` standard deviations
    /// (`sigma = (plus_tol_mm + minus_tol_mm) / (2 * sigma_count)`, commonly `3.0`).
    Normal {
        /// Half-tolerance span expressed in multiples of standard deviation (`> 0`).
        sigma_count: f64,
    },
    /// Uniform rectangular distribution across `[nominal - minus_tol_mm, nominal + plus_tol_mm]`.
    Uniform,
    /// Triangular distribution over `[nominal - minus_tol_mm, nominal + plus_tol_mm]` peaking at `nominal`.
    Triangular,
}

/// Single contributor dimension in a 1D linearized tolerance stack-up.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackDimension {
    /// Descriptive dimension name.
    pub name: String,
    /// Nominal dimension value in millimeters.
    pub nominal_mm: f64,
    /// Upper tolerance allowance above `nominal_mm` in millimeters (`>= 0`).
    pub plus_tol_mm: f64,
    /// Lower tolerance allowance below `nominal_mm` in millimeters (`>= 0`).
    pub minus_tol_mm: f64,
    /// Signed stack-up sensitivity multiplier `d(gap) / d(dim_k)` (dimensionless).
    pub sensitivity: f64,
    /// Statistical distribution across the tolerance zone.
    pub dist: DistributionKind,
}

/// Complete tolerance stack-up specification and bilateral assembly spec limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackSpec {
    /// Stack-up study identifier.
    pub name: String,
    /// Ordered list of contributing dimensions.
    pub dims: Vec<StackDimension>,
    /// Lower Specification Limit (LSL) of the assembly output dimension in millimeters.
    pub lsl_mm: f64,
    /// Upper Specification Limit (USL) of the assembly output dimension in millimeters.
    pub usl_mm: f64,
}

/// Analytical Root-Sum-Squares (RSS) and Worst-Case stack-up summary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RssResult {
    /// Mean assembly stack-up dimension in millimeters.
    pub nominal_mm: f64,
    /// Analytical root-sum-squares standard deviation in millimeters.
    pub sigma_mm: f64,
    /// Exact arithmetic worst-case minimum assembly dimension in millimeters.
    pub worst_min_mm: f64,
    /// Exact arithmetic worst-case maximum assembly dimension in millimeters.
    pub worst_max_mm: f64,
    /// Analytical Process Capability index `Cp = (USL - LSL) / (6 * sigma)`.
    pub cp: f64,
    /// Analytical Centered Process Capability index `Cpk = min((USL - mean)/(3*sigma), (mean - LSL)/(3*sigma))`.
    pub cpk: f64,
}

/// Vectorized Monte Carlo tolerance simulation output over `N` samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MonteCarloResult {
    /// Number of Monte Carlo realizations evaluated.
    pub samples: usize,
    /// Sample mean of the assembly stack-up output in millimeters.
    pub mean_mm: f64,
    /// Sample standard deviation (Bessel-corrected) in millimeters.
    pub std_mm: f64,
    /// Minimum realized assembly dimension across all samples in millimeters.
    pub min_mm: f64,
    /// Maximum realized assembly dimension across all samples in millimeters.
    pub max_mm: f64,
    /// Empirical Process Capability index `Cp = (USL - LSL) / (6 * std)`.
    pub cp: f64,
    /// Empirical Centered Process Capability index `Cpk = min((USL - mean)/(3*std), (mean - LSL)/(3*std))`.
    pub cpk: f64,
    /// Percentage of simulated assemblies strictly within `[lsl_mm, usl_mm]` (`0.0..=100.0`).
    pub yield_pct: f64,
}

/// Computes exact analytical Root-Sum-Squares (`RSS`), worst-case bounds, `Cp`, and `Cpk`.
pub fn compute_rss(spec: &StackSpec) -> Result<RssResult, SimError> {
    validate_stack_spec(spec)?;

    let mut nominal_mm = 0.0_f64;
    let mut var_sum = 0.0_f64;
    let mut worst_min_mm = 0.0_f64;
    let mut worst_max_mm = 0.0_f64;

    for dim in &spec.dims {
        let a = dim.nominal_mm - dim.minus_tol_mm;
        let b = dim.nominal_mm + dim.plus_tol_mm;
        let c = dim.nominal_mm.clamp(a, b);
        let s = dim.sensitivity;

        if s >= 0.0 {
            worst_min_mm += s * a;
            worst_max_mm += s * b;
        } else {
            worst_min_mm += s * b;
            worst_max_mm += s * a;
        }

        let (mean_k, var_k) = match dim.dist {
            DistributionKind::Normal { sigma_count } => {
                let mu = 0.5 * (a + b);
                let std = (b - a) / (2.0 * sigma_count);
                (mu, std * std)
            }
            DistributionKind::Uniform => {
                let mu = 0.5 * (a + b);
                let span = b - a;
                (mu, (span * span) / 12.0)
            }
            DistributionKind::Triangular => {
                let mu = (a + b + c) / 3.0;
                let var = (a * a + b * b + c * c - a * b - a * c - b * c) / 18.0;
                (mu, var.max(0.0))
            }
        };

        nominal_mm += s * mean_k;
        var_sum += s * s * var_k;
    }

    let sigma_mm = var_sum.sqrt();
    if !sigma_mm.is_finite() || sigma_mm <= 0.0 {
        return Err(SimError::InvalidParameter(
            "tolerance stack-up produces zero total variance; at least one active tolerance must be > 0"
                .to_string(),
        ));
    }

    let cp = (spec.usl_mm - spec.lsl_mm) / (6.0 * sigma_mm);
    let cpk = ((spec.usl_mm - nominal_mm) / (3.0 * sigma_mm))
        .min((nominal_mm - spec.lsl_mm) / (3.0 * sigma_mm));

    Ok(RssResult {
        nominal_mm,
        sigma_mm,
        worst_min_mm,
        worst_max_mm,
        cp,
        cpk,
    })
}

/// Runs a vectorized `[samples, K]` Monte Carlo tolerance simulation on `client` and computes
/// sample mean, standard deviation, extrema, `Cp`, `Cpk`, and spec-limit yield percentage.
pub fn run_monte_carlo<R>(
    spec: &StackSpec,
    samples: usize,
    seed: u64,
    client: &R::Client,
    dtype: DType,
) -> Result<MonteCarloResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RandomOps<R>,
{
    check_float_dtype::<R>(dtype)?;
    validate_stack_spec(spec)?;
    if samples < 2 {
        return Err(SimError::InvalidParameter(format!(
            "Monte Carlo requires samples >= 2 for sample standard deviation, got {samples}"
        )));
    }

    let k_dims = spec.dims.len();
    let device = client.device();
    let mut cols: Vec<Tensor<R>> = Vec::with_capacity(k_dims);
    let mut sens_vals = Vec::with_capacity(k_dims);

    for (col_idx, dim) in spec.dims.iter().enumerate() {
        let a = dim.nominal_mm - dim.minus_tol_mm;
        let b = dim.nominal_mm + dim.plus_tol_mm;
        let c = dim.nominal_mm.clamp(a, b);
        let col_seed = seed.wrapping_add((col_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let col_t = if (b - a).abs() <= 0.0 {
            tensor_from_f64::<R>(&vec![dim.nominal_mm; samples], &[samples, 1], dtype, device)?
        } else {
            match dim.dist {
                DistributionKind::Normal { sigma_count } => {
                    let mu = 0.5 * (a + b);
                    let std = (b - a) / (2.0 * sigma_count);
                    let z = client.randn_seeded(&[samples, 1], dtype, col_seed)?;
                    client.fused_mul_add_scalar(&z, std, mu)?
                }
                DistributionKind::Uniform => {
                    let u = client.rand_seeded(&[samples, 1], dtype, col_seed)?;
                    client.fused_mul_add_scalar(&u, b - a, a)?
                }
                DistributionKind::Triangular => {
                    let u = client.rand_seeded(&[samples, 1], dtype, col_seed)?;
                    let span = b - a;
                    let fc = ((c - a) / span).clamp(0.0, 1.0);
                    if fc <= 1e-12 {
                        let one_minus_u = client.rsub_scalar(&u, 1.0)?;
                        let prod = client.mul_scalar(&one_minus_u, span * (b - c))?;
                        let root = client.sqrt(&prod)?;
                        client.rsub_scalar(&root, b)?
                    } else if fc >= 1.0 - 1e-12 {
                        let prod = client.mul_scalar(&u, span * (c - a))?;
                        let root = client.sqrt(&prod)?;
                        client.add_scalar(&root, a)?
                    } else {
                        let left_prod = client.mul_scalar(&u, span * (c - a))?;
                        let left = client.add_scalar(&client.sqrt(&left_prod)?, a)?;

                        let one_minus_u = client.rsub_scalar(&u, 1.0)?;
                        let right_prod = client.mul_scalar(&one_minus_u, span * (b - c))?;
                        let right = client.rsub_scalar(&client.sqrt(&right_prod)?, b)?;

                        let fc_t =
                            tensor_from_f64::<R>(&vec![fc; samples], &[samples, 1], dtype, device)?;
                        let mask = client.lt(&u, &fc_t)?;
                        client.where_cond(&mask, &left, &right)?
                    }
                }
            }
        };

        cols.push(col_t);
        sens_vals.push(dim.sensitivity);
    }

    let x_mat = if cols.len() == 1 {
        cols[0].clone()
    } else {
        let refs: Vec<&Tensor<R>> = cols.iter().collect();
        client.cat(&refs, 1)?
    };
    let s_vec = tensor_from_f64::<R>(&sens_vals, &[k_dims, 1], dtype, device)?;

    // Vectorized stack-up output: Y = X @ S with shape [samples, 1].
    let y_t = client.matmul(&x_mat.contiguous()?, &s_vec.contiguous()?)?;

    let mean_t = client.mean(&y_t, &[0], false)?;
    let std_t = client.std(&y_t, &[0], false, 1)?;
    let min_t = client.min(&y_t, &[0], false)?;
    let max_t = client.max(&y_t, &[0], false)?;

    let lsl_t = tensor_from_f64::<R>(&vec![spec.lsl_mm; samples], &[samples, 1], dtype, device)?;
    let usl_t = tensor_from_f64::<R>(&vec![spec.usl_mm; samples], &[samples, 1], dtype, device)?;
    let ge_lsl = client.ge(&y_t, &lsl_t)?;
    let le_usl = client.le(&y_t, &usl_t)?;
    let in_spec = client.mul(&ge_lsl, &le_usl)?;
    let pass_sum_t = client.sum(&in_spec, &[0], false)?;

    let mean_mm = tensor_scalar_f64(&mean_t)?;
    let std_mm = tensor_scalar_f64(&std_t)?;
    let min_mm = tensor_scalar_f64(&min_t)?;
    let max_mm = tensor_scalar_f64(&max_t)?;
    let pass_count = tensor_scalar_f64(&pass_sum_t)?;

    if !std_mm.is_finite() || std_mm <= 0.0 {
        return Err(SimError::Solver(
            "Monte Carlo simulation produced non-positive standard deviation".to_string(),
        ));
    }

    let cp = (spec.usl_mm - spec.lsl_mm) / (6.0 * std_mm);
    let cpk =
        ((spec.usl_mm - mean_mm) / (3.0 * std_mm)).min((mean_mm - spec.lsl_mm) / (3.0 * std_mm));
    let yield_pct = ((pass_count / (samples as f64)) * 100.0).clamp(0.0, 100.0);

    Ok(MonteCarloResult {
        samples,
        mean_mm,
        std_mm,
        min_mm,
        max_mm,
        cp,
        cpk,
        yield_pct,
    })
}

fn validate_stack_spec(spec: &StackSpec) -> Result<(), SimError> {
    if spec.dims.is_empty() {
        return Err(SimError::InvalidParameter(
            "StackSpec must contain at least one dimension".to_string(),
        ));
    }
    if !spec.lsl_mm.is_finite() || !spec.usl_mm.is_finite() || spec.usl_mm <= spec.lsl_mm {
        return Err(SimError::InvalidParameter(format!(
            "StackSpec requires finite lsl_mm < usl_mm, got [{}, {}]",
            spec.lsl_mm, spec.usl_mm
        )));
    }
    for dim in &spec.dims {
        if !dim.nominal_mm.is_finite()
            || !dim.plus_tol_mm.is_finite()
            || !dim.minus_tol_mm.is_finite()
            || !dim.sensitivity.is_finite()
        {
            return Err(SimError::InvalidParameter(format!(
                "stack dimension `{}` contains non-finite values",
                dim.name
            )));
        }
        if dim.plus_tol_mm < 0.0 || dim.minus_tol_mm < 0.0 {
            return Err(SimError::InvalidParameter(format!(
                "stack dimension `{}` tolerances must be non-negative",
                dim.name
            )));
        }
        if let DistributionKind::Normal { sigma_count } = dim.dist
            && (!sigma_count.is_finite() || sigma_count <= 0.0)
        {
            return Err(SimError::InvalidParameter(format!(
                "stack dimension `{}` Normal sigma_count must be > 0, got {sigma_count}",
                dim.name
            )));
        }
    }
    Ok(())
}
