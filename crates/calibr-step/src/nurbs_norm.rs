//! Normalization of STEP B-spline curves and surfaces into clamped `cadr::nurbs` primitives.

use cadr::nurbs::{NurbsCurve, NurbsSurface, check_clamped_knots};

use crate::error::StepError;

/// STEP `knot_type` specification on `B_SPLINE_CURVE_WITH_KNOTS` / `B_SPLINE_SURFACE_WITH_KNOTS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKnotSpec {
    /// Explicit knot vector provided without special uniform structure (`.UNSPECIFIED.`).
    Unspecified,
    /// Uniformly spaced knots (`.UNIFORM_KNOTS.`).
    Uniform,
    /// Clamped uniform interior knots (`.QUASI_UNIFORM_KNOTS.`).
    QuasiUniform,
    /// Piecewise Bezier knot multiplicity layout (`.PIECEWISE_BEZIER_KNOTS.`).
    PiecewiseBezier,
}

impl StepKnotSpec {
    /// Parses a STEP enumeration name (without dots, case-insensitive) into [`StepKnotSpec`].
    pub fn from_step_enum(name: &str) -> Self {
        match name.to_ascii_uppercase().as_str() {
            "UNIFORM_KNOTS" => Self::Uniform,
            "QUASI_UNIFORM_KNOTS" => Self::QuasiUniform,
            "PIECEWISE_BEZIER_KNOTS" => Self::PiecewiseBezier,
            _ => Self::Unspecified,
        }
    }
}

/// Decoded STEP B-spline curve attributes prior to knot normalization.
#[derive(Debug, Clone, Copy)]
pub struct StepNurbsCurveSpec<'a> {
    /// Polynomial degree (`>= 1`).
    pub degree: usize,
    /// Cartesian control points `[x, y, z]`.
    pub points: &'a [[f64; 3]],
    /// Optional positive rational weights matching `points.len()`.
    pub weights: Option<&'a [f64]>,
    /// Multiplicity per unique knot value in `knots`.
    pub knot_multiplicities: &'a [usize],
    /// Distinct or repeated knot values.
    pub knots: &'a [f64],
    /// STEP `knot_spec` enumeration.
    pub knot_spec: StepKnotSpec,
}

/// Decoded STEP B-spline surface attributes prior to knot normalization.
#[derive(Debug, Clone, Copy)]
pub struct StepNurbsSurfaceSpec<'a> {
    /// Polynomial degree along `u` (`>= 1`).
    pub degree_u: usize,
    /// Polynomial degree along `v` (`>= 1`).
    pub degree_v: usize,
    /// Number of control points along `u`.
    pub num_u: usize,
    /// Number of control points along `v`.
    pub num_v: usize,
    /// Cartesian control net in row-major `[u][v]` order (`num_u * num_v`).
    pub points: &'a [[f64; 3]],
    /// Optional positive rational weights in row-major `[u][v]` order.
    pub weights: Option<&'a [f64]>,
    /// Multiplicity per knot value in `u_knots`.
    pub u_multiplicities: &'a [usize],
    /// Knot values along `u`.
    pub u_knots: &'a [f64],
    /// Multiplicity per knot value in `v_knots`.
    pub v_multiplicities: &'a [usize],
    /// Knot values along `v`.
    pub v_knots: &'a [f64],
    /// STEP `knot_spec` enumeration.
    pub knot_spec: StepKnotSpec,
}

/// Normalizes a STEP B-spline curve definition into a clamped [`NurbsCurve`].
pub fn normalize_step_nurbs_curve(spec: &StepNurbsCurveSpec<'_>) -> Result<NurbsCurve, StepError> {
    let n = spec.points.len();
    if spec.degree == 0 || n <= spec.degree {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: format!(
                "invalid B-spline curve degree {} for {n} control points",
                spec.degree
            ),
        });
    }
    let ctrl_h = to_homogeneous_vec(spec.points, spec.weights)?;
    let mut lines: Vec<Vec<[f64; 4]>> = ctrl_h.into_iter().map(|p| vec![p]).collect();
    let knots = normalize_axis(
        spec.degree,
        spec.knot_multiplicities,
        spec.knots,
        spec.knot_spec,
        &mut lines,
    )?;
    let flat: Vec<[f64; 4]> = lines.into_iter().flatten().collect();
    Ok(NurbsCurve::new(spec.degree, knots, flat)?)
}

/// Normalizes a STEP B-spline surface definition into a clamped [`NurbsSurface`].
pub fn normalize_step_nurbs_surface(
    spec: &StepNurbsSurfaceSpec<'_>,
) -> Result<NurbsSurface, StepError> {
    let expected = spec
        .num_u
        .checked_mul(spec.num_v)
        .ok_or_else(|| StepError::InvalidEntity {
            id: 0,
            message: "B-spline surface control grid overflows usize".to_string(),
        })?;
    if spec.points.len() != expected {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: format!(
                "B-spline surface expected {expected} control points, got {}",
                spec.points.len()
            ),
        });
    }
    if spec.degree_u == 0
        || spec.degree_v == 0
        || spec.num_u <= spec.degree_u
        || spec.num_v <= spec.degree_v
    {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: format!(
                "invalid B-spline surface degrees ({}, {}) for grid {}x{}",
                spec.degree_u, spec.degree_v, spec.num_u, spec.num_v
            ),
        });
    }

    let ctrl_h = to_homogeneous_vec(spec.points, spec.weights)?;

    // Normalize along u: each u-station owns a row of num_v points.
    let mut u_lines: Vec<Vec<[f64; 4]>> = ctrl_h
        .chunks_exact(spec.num_v)
        .map(|row| row.to_vec())
        .collect();
    let knots_u = normalize_axis(
        spec.degree_u,
        spec.u_multiplicities,
        spec.u_knots,
        spec.knot_spec,
        &mut u_lines,
    )?;
    let norm_num_u = u_lines.len();

    // Transpose into v-lines: each v-station owns a column of norm_num_u points.
    let mut v_lines: Vec<Vec<[f64; 4]>> = vec![Vec::with_capacity(norm_num_u); spec.num_v];
    for row in &u_lines {
        for (j, &pt) in row.iter().enumerate() {
            v_lines[j].push(pt);
        }
    }
    let knots_v = normalize_axis(
        spec.degree_v,
        spec.v_multiplicities,
        spec.v_knots,
        spec.knot_spec,
        &mut v_lines,
    )?;
    let norm_num_v = v_lines.len();

    // Transpose back into row-major [u][v] order.
    let mut flat = Vec::with_capacity(norm_num_u * norm_num_v);
    for i in 0..norm_num_u {
        for col in &v_lines {
            flat.push(col[i]);
        }
    }

    Ok(NurbsSurface::new(
        spec.degree_u,
        spec.degree_v,
        knots_u,
        knots_v,
        norm_num_u,
        norm_num_v,
        flat,
    )?)
}

/// Compresses a clamped knot vector into STEP `(knot_multiplicities, unique_knots)`.
pub fn compress_knots_to_step(knots: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let mut mults: Vec<usize> = Vec::new();
    let mut unique: Vec<f64> = Vec::new();
    for &k in knots {
        if let Some(&last_k) = unique.last()
            && (k - last_k).abs() <= 1e-15
        {
            if let Some(last_m) = mults.last_mut() {
                *last_m += 1;
            }
        } else {
            unique.push(k);
            mults.push(1);
        }
    }
    (mults, unique)
}

/// Splits a [`NurbsCurve`] cleanly onto the sub-interval `t_range` if strictly smaller than its domain.
pub fn slice_nurbs_curve_to_range(
    curve: &NurbsCurve,
    t_range: (f64, f64),
) -> Result<NurbsCurve, StepError> {
    let (d0, d1) = curve.domain();
    let span = (d1 - d0).max(1e-12);
    let eps = 1e-11 * span;
    let mut cur = if t_range.0 > d0 + eps && t_range.0 < d1 - eps {
        curve.split(t_range.0)?.1
    } else {
        curve.clone()
    };
    let (c0, c1) = cur.domain();
    if t_range.1 > c0 + eps && t_range.1 < c1 - eps {
        cur = cur.split(t_range.1)?.0;
    }
    Ok(cur)
}

fn to_homogeneous_vec(
    points: &[[f64; 3]],
    weights: Option<&[f64]>,
) -> Result<Vec<[f64; 4]>, StepError> {
    if let Some(wts) = weights
        && wts.len() != points.len()
    {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: format!(
                "rational B-spline weight count {} does not match control point count {}",
                wts.len(),
                points.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(points.len());
    for (idx, &p) in points.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!("control point [{idx}] has non-finite coordinates"),
            });
        }
        let w = weights.map_or(1.0, |ws| ws[idx]);
        if !w.is_finite() || w <= 0.0 {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!(
                    "control point [{idx}] weight must be positive and finite, got {w}"
                ),
            });
        }
        out.push([p[0] * w, p[1] * w, p[2] * w, w]);
    }
    Ok(out)
}

fn normalize_axis(
    degree: usize,
    mults: &[usize],
    knots: &[f64],
    knot_spec: StepKnotSpec,
    lines: &mut Vec<Vec<[f64; 4]>>,
) -> Result<Vec<f64>, StepError> {
    let n = lines.len();
    let mut raw = expand_or_synthesize_knots(degree, n, mults, knots, knot_spec)?;

    if check_clamped_knots(&raw, degree, n).is_ok() {
        return Ok(raw);
    }

    // Handle exact-length unclamped or partially-clamped B-spline via Boehm knot insertion.
    if raw.len() == n + degree + 1 && raw[degree] < raw[n] {
        clamp_unclamped_via_boehm(degree, &mut raw, lines)?;
        if check_clamped_knots(&raw, degree, lines.len()).is_ok() {
            return Ok(raw);
        }
    }

    // Fallback structural normalization: clamp endpoint multiplicities to `degree + 1` and
    // cap interior multiplicities to `<= degree`.
    let repaired = clamp_and_cap_multiplicities(degree, &raw, lines)?;
    check_clamped_knots(&repaired, degree, lines.len())?;
    Ok(repaired)
}

fn expand_or_synthesize_knots(
    degree: usize,
    num_ctrl: usize,
    mults: &[usize],
    knots: &[f64],
    knot_spec: StepKnotSpec,
) -> Result<Vec<f64>, StepError> {
    if knots.is_empty() {
        return synthesize_knots(degree, num_ctrl, knot_spec);
    }
    if !mults.is_empty() && mults.len() != knots.len() {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: format!(
                "knot_multiplicities length {} does not match knots length {}",
                mults.len(),
                knots.len()
            ),
        });
    }
    for (idx, &k) in knots.iter().enumerate() {
        if !k.is_finite() {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!("non-finite B-spline knot[{idx}] = {k}"),
            });
        }
    }
    for pair in knots.windows(2) {
        if pair[0] > pair[1] {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!("non-monotonic B-spline knots: {} > {}", pair[0], pair[1]),
            });
        }
    }

    let max_reasonable = num_ctrl
        .saturating_add(degree)
        .saturating_add(1)
        .saturating_add(4 * (degree + 1))
        .saturating_add(64);
    let mut expanded = Vec::new();
    for (idx, &k) in knots.iter().enumerate() {
        let m = if mults.is_empty() { 1 } else { mults[idx] };
        if m == 0 {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!("B-spline knot[{idx}] has zero multiplicity"),
            });
        }
        if expanded.len().saturating_add(m) > max_reasonable {
            return Err(StepError::InvalidEntity {
                id: 0,
                message: format!("excessive B-spline knot multiplicity {m}"),
            });
        }
        expanded.resize(expanded.len() + m, k);
    }
    Ok(expanded)
}

fn synthesize_knots(
    degree: usize,
    num_ctrl: usize,
    spec: StepKnotSpec,
) -> Result<Vec<f64>, StepError> {
    let total = num_ctrl + degree + 1;
    let mut out = Vec::with_capacity(total);
    match spec {
        StepKnotSpec::Uniform => {
            out.extend((0..total).map(|i| i as f64));
        }
        StepKnotSpec::PiecewiseBezier => {
            if !(num_ctrl - 1).is_multiple_of(degree) {
                return Err(StepError::InvalidEntity {
                    id: 0,
                    message: format!(
                        "piecewise Bezier requires (num_ctrl - 1) divisible by degree, got n={num_ctrl}, p={degree}"
                    ),
                });
            }
            let segs = (num_ctrl - 1) / degree;
            out.resize(degree + 1, 0.0);
            for s in 1..segs {
                out.resize(out.len() + degree, s as f64);
            }
            out.resize(out.len() + degree + 1, segs as f64);
        }
        StepKnotSpec::QuasiUniform | StepKnotSpec::Unspecified => {
            let max_u = (num_ctrl - degree) as f64;
            out.resize(degree + 1, 0.0);
            for i in 1..(num_ctrl - degree) {
                out.push(i as f64);
            }
            out.resize(out.len() + degree + 1, max_u);
        }
    }
    Ok(out)
}

fn clamp_unclamped_via_boehm(
    degree: usize,
    knots: &mut Vec<f64>,
    lines: &mut Vec<Vec<[f64; 4]>>,
) -> Result<(), StepError> {
    let n_orig = lines.len();
    let u_min = knots[degree];
    let u_max = knots[n_orig];
    if u_min >= u_max {
        return Ok(());
    }

    // Clamp left endpoint at u_min.
    let mut s_min = knots.iter().filter(|&&k| k == u_min).count();
    if s_min < degree {
        boehm_insert_unclamped(degree, knots, lines, u_min, degree - s_min)?;
        s_min = knots.iter().filter(|&&k| k == u_min).count();
    }
    if let Some(first_min) = knots.iter().position(|&k| k == u_min) {
        if s_min == degree && first_min >= 1 {
            let drop = first_min - 1;
            knots.drain(..drop);
            lines.drain(..drop);
            if let Some(first) = knots.first_mut() {
                *first = u_min;
            }
        } else if s_min > degree {
            let drop = first_min + (s_min - (degree + 1));
            if drop < lines.len() {
                knots.drain(..drop);
                lines.drain(..drop);
            }
        }
    }

    // Clamp right endpoint at u_max.
    let mut s_max = knots.iter().filter(|&&k| k == u_max).count();
    if s_max < degree {
        boehm_insert_unclamped(degree, knots, lines, u_max, degree - s_max)?;
        s_max = knots.iter().filter(|&&k| k == u_max).count();
    }
    if let Some(last_max) = knots.iter().rposition(|&k| k == u_max) {
        let tail = knots.len() - 1 - last_max;
        if s_max == degree && tail >= 1 {
            let drop = tail - 1;
            knots.truncate(knots.len() - drop);
            lines.truncate(lines.len() - drop);
            if let Some(last) = knots.last_mut() {
                *last = u_max;
            }
        } else if s_max > degree {
            let drop = tail + (s_max - (degree + 1));
            if drop < lines.len() {
                knots.truncate(knots.len() - drop);
                lines.truncate(lines.len() - drop);
            }
        }
    }

    Ok(())
}

fn boehm_insert_unclamped(
    degree: usize,
    knots: &mut Vec<f64>,
    lines: &mut Vec<Vec<[f64; 4]>>,
    u: f64,
    times: usize,
) -> Result<(), StepError> {
    if times == 0 || lines.is_empty() {
        return Ok(());
    }
    let width = lines[0].len();
    let n_ctrl = lines.len();
    let n = n_ctrl - 1;

    let mut span = None;
    for i in degree..(knots.len() - 1) {
        if u >= knots[i] && u < knots[i + 1] {
            span = Some(i);
            break;
        }
    }
    let Some(k) = span else {
        return Ok(());
    };
    let mut s = 0usize;
    let mut idx = k;
    while knots.get(idx).is_some_and(|&kv| kv == u) {
        s += 1;
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    if times > degree.saturating_sub(s) {
        return Ok(());
    }

    let mut new_knots = Vec::with_capacity(knots.len() + times);
    new_knots.extend_from_slice(&knots[..=k]);
    new_knots.resize(k + 1 + times, u);
    new_knots.extend_from_slice(&knots[k + 1..]);

    let mut new_lines = vec![vec![[0.0; 4]; width]; n_ctrl + times];
    for i in 0..=(k - degree) {
        new_lines[i].clone_from(&lines[i]);
    }
    for i in (k - s)..=n {
        new_lines[i + times].clone_from(&lines[i]);
    }

    let rw_len = degree - s + 1;
    let mut rw = vec![[0.0; 4]; rw_len];
    for col in 0..width {
        for (i, slot) in rw.iter_mut().enumerate() {
            *slot = lines[k - degree + i][col];
        }
        let mut left_idx = k - degree;
        for j in 1..=times {
            left_idx = k - degree + j;
            for i in 0..=(degree - j - s) {
                let denom = knots[i + k + 1] - knots[left_idx + i];
                if denom <= 0.0 {
                    return Err(StepError::InvalidEntity {
                        id: 0,
                        message: "degenerate knot interval during unclamped Boehm insertion"
                            .to_string(),
                    });
                }
                let alpha = (u - knots[left_idx + i]) / denom;
                let beta = 1.0 - alpha;
                let a = rw[i];
                let b = rw[i + 1];
                rw[i] = [
                    beta * a[0] + alpha * b[0],
                    beta * a[1] + alpha * b[1],
                    beta * a[2] + alpha * b[2],
                    beta * a[3] + alpha * b[3],
                ];
            }
            new_lines[left_idx][col] = rw[0];
            new_lines[k + times - j - s][col] = rw[degree - j - s];
        }
        let rem = (k - s).saturating_sub(left_idx);
        for (offset, item) in rw.iter().enumerate().take(rem).skip(1) {
            new_lines[left_idx + offset][col] = *item;
        }
    }

    *knots = new_knots;
    *lines = new_lines;
    Ok(())
}

fn clamp_and_cap_multiplicities(
    degree: usize,
    raw_knots: &[f64],
    lines: &mut Vec<Vec<[f64; 4]>>,
) -> Result<Vec<f64>, StepError> {
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for &k in raw_knots {
        if let Some((last_k, last_m)) = groups.last_mut()
            && k == *last_k
        {
            *last_m += 1;
        } else {
            groups.push((k, 1));
        }
    }
    if groups.len() < 2 {
        return Err(StepError::InvalidEntity {
            id: 0,
            message: "B-spline requires at least two distinct knot values".to_string(),
        });
    }

    let last_idx = groups.len() - 1;
    groups[0].1 = degree + 1;
    groups[last_idx].1 = degree + 1;

    // Remove redundant C^0 duplicate control lines when an interior knot has multiplicity > degree
    // and total knots already matches `lines.len() + degree + 1`.
    let mut total_k: usize = groups.iter().map(|&(_, m)| m).sum();
    let mut expected_k = lines.len() + degree + 1;

    if total_k == expected_k {
        let mut cursor = degree + 1;
        for (_, m) in groups.iter_mut().take(last_idx).skip(1) {
            if *m > degree {
                let excess = *m - degree;
                let ctrl_idx = cursor;
                let can_drop = excess == 1
                    && ctrl_idx > 0
                    && ctrl_idx < lines.len()
                    && lines_approx_equal(&lines[ctrl_idx - 1], &lines[ctrl_idx], 1e-9);
                if can_drop {
                    lines.remove(ctrl_idx);
                    *m -= 1;
                    total_k -= 1;
                    expected_k -= 1;
                }
            }
            cursor += *m;
        }
    }

    // If excess knots exist beyond `lines.len() + degree + 1`, cap interior multiplicities down
    // toward `degree` up to the excess budget.
    if total_k > expected_k {
        let mut to_trim = total_k - expected_k;
        for (_, m) in groups.iter_mut().take(last_idx).skip(1) {
            if *m > degree && to_trim > 0 {
                let drop = (*m - degree).min(to_trim);
                *m -= drop;
                to_trim -= drop;
            }
        }
    }

    // Ensure every remaining interior knot strictly satisfies `mult <= degree` while preserving length.
    let mut final_knots = Vec::with_capacity(groups.iter().map(|&(_, m)| m).sum());
    final_knots.resize(degree + 1, groups[0].0);

    let span = (groups[last_idx].0 - groups[0].0).max(1.0);
    for g_idx in 1..last_idx {
        let (val, mult) = groups[g_idx];
        let next_val = groups[g_idx + 1].0;
        let step = ((next_val - val) * 1e-6).min(1e-12 * span);
        if mult <= degree {
            final_knots.resize(final_knots.len() + mult, val);
        } else {
            final_knots.resize(final_knots.len() + degree, val);
            let extra = mult - degree;
            let micro = step / ((extra + 1) as f64);
            for j in 1..=extra {
                final_knots.push(val + (j as f64) * micro);
            }
        }
    }
    final_knots.resize(final_knots.len() + degree + 1, groups[last_idx].0);

    Ok(final_knots)
}

fn lines_approx_equal(a: &[[f64; 4]], b: &[[f64; 4]], tol: f64) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (pa, pb) in a.iter().zip(b.iter()) {
        let wa = pa[3];
        let wb = pb[3];
        if wa <= 0.0 || wb <= 0.0 {
            return false;
        }
        let dx = pa[0] / wa - pb[0] / wb;
        let dy = pa[1] / wa - pb[1] / wb;
        let dz = pa[2] / wa - pb[2] / wb;
        if (dx * dx + dy * dy + dz * dz).sqrt() > tol {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_clamped_unclamped_and_wrong_mult_curves() -> Result<(), StepError> {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 0.0, 0.0],
        ];

        // Endpoint mult = degree (2) instead of degree + 1 (3).
        let c_short_mult = normalize_step_nurbs_curve(&StepNurbsCurveSpec {
            degree: 2,
            points: &pts,
            weights: None,
            knot_multiplicities: &[2, 1, 2],
            knots: &[0.0, 0.5, 1.0],
            knot_spec: StepKnotSpec::Unspecified,
        })?;
        assert_eq!(c_short_mult.knots(), &[0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);

        // Unclamped uniform B-spline [0, 1, 2, 3, 4, 5, 6] for degree 2, 4 ctrl pts.
        let c_unclamped = normalize_step_nurbs_curve(&StepNurbsCurveSpec {
            degree: 2,
            points: &pts,
            weights: None,
            knot_multiplicities: &[],
            knots: &[],
            knot_spec: StepKnotSpec::Uniform,
        })?;
        assert_eq!(c_unclamped.domain(), (2.0, 4.0));
        // On uniform quadratic [0..6] at u=3, N_{1,2}(3)=0.5 and N_{2,2}(3)=0.5 -> 0.5*(P1+P2) = [1.5, 2.0, 0.0].
        let mid = c_unclamped.eval(3.0)?;
        assert!((mid[0] - 1.5).abs() < 1e-12 && (mid[1] - 2.0).abs() < 1e-12);

        // Interior knot multiplicity > degree (mult = 3 for degree = 2) with C^0 duplicate point.
        let pts_c0 = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [4.0, 0.0, 0.0],
        ];
        let c_cap = normalize_step_nurbs_curve(&StepNurbsCurveSpec {
            degree: 2,
            points: &pts_c0,
            weights: None,
            knot_multiplicities: &[3, 3, 3],
            knots: &[0.0, 0.5, 1.0],
            knot_spec: StepKnotSpec::Unspecified,
        })?;
        assert_eq!(c_cap.num_control_points(), 5);
        assert!((c_cap.eval(0.5)?[0] - 2.0).abs() < 1e-12);
        Ok(())
    }
}
