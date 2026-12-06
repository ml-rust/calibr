//! Freehand stroke simplification (Ramer-Douglas-Peucker) and cubic NURBS interpolation.

use cadr::nurbs::NurbsCurve2d;

use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, check_finite2, dist2};

/// Fits a smooth clamped 2D NURBS curve to a freehand stroke using Ramer-Douglas-Peucker
/// polyline simplification followed by global chord-length cubic B-spline interpolation.
///
/// When `closed` is `true`, the stroke is simplified as a closed loop and interpolated so the
/// start and end endpoints meet exactly (`eval(t0) == eval(t1)`).
pub fn fit_scribble_nurbs(
    points: &[[f64; 2]],
    simplify_tol: f64,
    closed: bool,
) -> Result<NurbsCurve2d, SketchError> {
    if !simplify_tol.is_finite() || simplify_tol < 0.0 {
        return Err(SketchError::DegenerateGeometry(format!(
            "simplify_tol must be finite and non-negative, got {simplify_tol}"
        )));
    }
    for (idx, &p) in points.iter().enumerate() {
        check_finite2(p, &format!("scribble point[{idx}]"))?;
    }

    // Remove consecutive duplicate points.
    let mut dedup: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for &p in points {
        if dedup
            .last()
            .is_none_or(|&prev| dist2(prev, p) > DEGEN_LEN_TOL)
        {
            dedup.push(p);
        }
    }
    if closed
        && dedup.len() >= 2
        && let (Some(&first), Some(&last)) = (dedup.first(), dedup.last())
        && dist2(first, last) <= DEGEN_LEN_TOL
    {
        dedup.pop();
    }

    let min_pts = if closed { 3 } else { 2 };
    if dedup.len() < min_pts {
        return Err(SketchError::DegenerateGeometry(format!(
            "fit_scribble_nurbs requires at least {min_pts} distinct points, got {}",
            dedup.len()
        )));
    }

    let mut simplified = if closed {
        rdp_closed(&dedup, simplify_tol)
    } else {
        rdp_open(&dedup, simplify_tol)
    };

    if closed {
        if simplified.len() < 3 {
            // Fall back to at least 3 well-spaced points from the deduplicated loop.
            let n = dedup.len();
            simplified = vec![dedup[0], dedup[n / 3], dedup[(2 * n) / 3]];
        }
        let first = simplified[0];
        simplified.push(first);
    }

    interpolate_bspline_2d(&simplified)
}

fn rdp_open(pts: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 2 || tol <= 0.0 {
        return pts.to_vec();
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let mut stack = vec![(0usize, pts.len() - 1)];

    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo + 1 {
            continue;
        }
        let a = pts[lo];
        let b = pts[hi];
        let mut best_idx = lo;
        let mut best_dist = -1.0_f64;
        for (i, &p) in pts.iter().enumerate().take(hi).skip(lo + 1) {
            let d = point_to_segment_dist(p, a, b);
            if d > best_dist {
                best_dist = d;
                best_idx = i;
            }
        }
        if best_dist > tol {
            keep[best_idx] = true;
            stack.push((lo, best_idx));
            stack.push((best_idx, hi));
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| if keep[i] { Some(p) } else { None })
        .collect()
}

fn rdp_closed(pts: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 3 || tol <= 0.0 {
        return pts.to_vec();
    }
    // Split the closed loop at the vertex farthest from pts[0] into two open chains.
    let mut split_idx = 1usize;
    let mut max_d = -1.0_f64;
    for (i, &p) in pts.iter().enumerate().skip(1) {
        let d = dist2(pts[0], p);
        if d > max_d {
            max_d = d;
            split_idx = i;
        }
    }

    let first_half = rdp_open(&pts[..=split_idx], tol);
    let mut second_input = Vec::with_capacity(pts.len() - split_idx + 1);
    second_input.extend_from_slice(&pts[split_idx..]);
    second_input.push(pts[0]);
    let second_half = rdp_open(&second_input, tol);

    let mut combined = first_half;
    if second_half.len() > 2 {
        combined.extend_from_slice(&second_half[1..second_half.len() - 1]);
    }
    combined
}

fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq <= DEGEN_LEN_TOL {
        return dist2(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
    let proj = [a[0] + t * dx, a[1] + t * dy];
    dist2(p, proj)
}

/// Global chord-length B-spline interpolation (Piegl & Tiller, Algorithm A9.1).
fn interpolate_bspline_2d(pts: &[[f64; 2]]) -> Result<NurbsCurve2d, SketchError> {
    let n = pts.len();
    if n < 2 {
        return Err(SketchError::DegenerateGeometry(
            "cannot interpolate fewer than 2 points".to_string(),
        ));
    }
    let degree = (n - 1).min(3);

    // Chord-length parameterization.
    let mut params = vec![0.0_f64; n];
    let mut total_len = 0.0_f64;
    for i in 1..n {
        total_len += dist2(pts[i - 1], pts[i]);
        params[i] = total_len;
    }
    if total_len <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(
            "scribble stroke has zero total chord length".to_string(),
        ));
    }
    for u in &mut params {
        *u /= total_len;
    }
    params[0] = 0.0;
    params[n - 1] = 1.0;

    // Clamped knot vector via Piegl & Tiller averaging.
    let num_knots = n + degree + 1;
    let mut knots = vec![0.0_f64; num_knots];
    for k in knots.iter_mut().skip(n) {
        *k = 1.0;
    }
    for j in 1..(n - degree) {
        let mut sum = 0.0_f64;
        for &u in &params[j..(j + degree)] {
            sum += u;
        }
        knots[j + degree] = sum / (degree as f64);
    }

    // Assemble collocation matrix A[k, i] = N_{i, degree}(params[k]).
    let mut mat = vec![0.0_f64; n * n];
    let mut rhs_x = vec![0.0_f64; n];
    let mut rhs_y = vec![0.0_f64; n];
    for k in 0..n {
        let u = params[k];
        let span = find_knot_span(n - 1, degree, u, &knots);
        let basis = eval_bspline_basis(span, u, degree, &knots);
        for (j, &val) in basis.iter().enumerate().take(degree + 1) {
            let col = span + j - degree;
            mat[k * n + col] = val;
        }
        rhs_x[k] = pts[k][0];
        rhs_y[k] = pts[k][1];
    }

    let (cx, cy) = solve_linear_system_2rhs(n, &mut mat, &mut rhs_x, &mut rhs_y)?;
    let mut ctrl_pts = Vec::with_capacity(n);
    for i in 0..n {
        ctrl_pts.push([cx[i], cy[i], 1.0]);
    }

    NurbsCurve2d::new(degree, knots, ctrl_pts)
        .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))
}

fn find_knot_span(n_last: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    if u >= knots[n_last + 1] {
        return n_last;
    }
    if u <= knots[degree] {
        return degree;
    }
    let mut low = degree;
    let mut high = n_last + 1;
    let mut mid = (low + high) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            high = mid;
        } else {
            low = mid;
        }
        mid = (low + high) / 2;
    }
    mid
}

fn eval_bspline_basis(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
    let mut n_vals = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];
    n_vals[0] = 1.0;

    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0_f64;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 1e-15 {
                n_vals[r] / denom
            } else {
                0.0
            };
            n_vals[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n_vals[j] = saved;
    }
    n_vals
}

fn solve_linear_system_2rhs(
    n: usize,
    a: &mut [f64],
    bx: &mut [f64],
    by: &mut [f64],
) -> Result<(Vec<f64>, Vec<f64>), SketchError> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-14 {
            return Err(SketchError::DegenerateGeometry(
                "singular B-spline interpolation matrix".to_string(),
            ));
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            bx.swap(col, pivot_row);
            by.swap(col, pivot_row);
        }
        let piv = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            bx[row] -= factor * bx[col];
            by[row] -= factor * by[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sx = bx[row];
        let mut sy = by[row];
        for k in (row + 1)..n {
            let coeff = a[row * n + k];
            sx -= coeff * x[k];
            sy -= coeff * y[k];
        }
        let diag = a[row * n + row];
        x[row] = sx / diag;
        y[row] = sy / diag;
    }
    Ok((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn fit_scribble_nurbs_fits_32_point_noisy_circle_within_half_mm() -> Result<(), SketchError> {
        let radius = 25.0_f64;
        let n = 32usize;
        let mut stroke = Vec::with_capacity(n);
        for i in 0..n {
            let theta = (i as f64) * TAU / (n as f64);
            // Deterministic bounded radial jitter (+/- 0.15 mm).
            let jitter = 0.15 * ((i as f64) * 3.7).sin();
            let r = radius + jitter;
            stroke.push([r * theta.cos(), r * theta.sin()]);
        }

        let curve = fit_scribble_nurbs(&stroke, 0.2, true)?;
        assert_eq!(curve.degree(), 3);

        let (t0, t1) = curve.domain();
        let start = curve
            .eval(t0)
            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
        let end = curve
            .eval(t1)
            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
        assert!(dist2(start, end) < 1e-9, "closed curve endpoints must meet");

        let samples = 256usize;
        let mut max_radial_dev = 0.0_f64;
        for s in 0..=samples {
            let u = t0 + (t1 - t0) * (s as f64) / (samples as f64);
            let p = curve
                .eval(u)
                .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
            let dev = (p[0].hypot(p[1]) - radius).abs();
            if dev > max_radial_dev {
                max_radial_dev = dev;
            }
        }
        assert!(
            max_radial_dev < 0.5,
            "max radial deviation {max_radial_dev} mm exceeded 0.5 mm"
        );
        Ok(())
    }
}
