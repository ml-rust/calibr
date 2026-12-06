//! Internal 3D vector, rotation, bounding-box, and eigensolver utilities.

use std::f64::consts::FRAC_PI_2;

use crate::error::AssemblyError;

pub(crate) const AXIS_DEGEN_TOL: f64 = 1e-12;

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub(crate) fn neg3(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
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
pub(crate) fn norm_sq3(v: [f64; 3]) -> f64 {
    dot3(v, v)
}

#[inline]
pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    norm_sq3(v).sqrt()
}

#[inline]
pub(crate) fn canon_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

pub(crate) fn check_finite3(v: [f64; 3], label: &str) -> Result<(), AssemblyError> {
    if is_finite3(v) {
        Ok(())
    } else {
        Err(AssemblyError::InvalidParameter(format!(
            "{label} must have finite coordinates"
        )))
    }
}

pub(crate) fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], AssemblyError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len <= AXIS_DEGEN_TOL {
        return Err(AssemblyError::InvalidParameter(format!(
            "{label} must have non-zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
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
pub(crate) fn mul_mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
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
pub(crate) fn symmetrize3(m: &mut [[f64; 3]; 3]) {
    let m01 = 0.5 * (m[0][1] + m[1][0]);
    let m02 = 0.5 * (m[0][2] + m[2][0]);
    let m12 = 0.5 * (m[1][2] + m[2][1]);
    m[0][1] = m01;
    m[1][0] = m01;
    m[0][2] = m02;
    m[2][0] = m02;
    m[1][2] = m12;
    m[2][1] = m12;
}

/// Restores exact right-handed `SO(3)` orthonormality on a rotation matrix via Gram-Schmidt.
pub(crate) fn reorthonormalize_rot(rot: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], AssemblyError> {
    let c0_raw = [rot[0][0], rot[1][0], rot[2][0]];
    let c1_raw = [rot[0][1], rot[1][1], rot[2][1]];
    let c0 = normalize3(c0_raw, "rotation column 0")?;
    let c1_proj = sub3(c1_raw, scale3(c0, dot3(c1_raw, c0)));
    let c1 = normalize3(c1_proj, "rotation column 1")?;
    let c2 = normalize3(cross3(c0, c1), "rotation column 2")?;
    Ok([
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ])
}

/// Returns right-handed orthonormal complement `(e1, e2)` perpendicular to `axis` (`e1 x e2 = unit(axis)`).
pub(crate) fn orthonormal_complement(
    axis: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), AssemblyError> {
    let u = normalize3(axis, "frame axis")?;
    let seed = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = normalize3(cross3(seed, u), "orthonormal complement e1")?;
    let e2 = normalize3(cross3(u, e1), "orthonormal complement e2")?;
    Ok((e1, e2))
}

/// Solves symmetric 3x3 eigensystem sorted ascending (`I_1 <= I_2 <= I_3`) with right-handed `det = +1`.
pub(crate) fn jacobi_eigen_sym3(
    a: [[f64; 3]; 3],
) -> Result<([f64; 3], [[f64; 3]; 3]), AssemblyError> {
    let scale = a.iter().flatten().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !scale.is_finite() {
        return Err(AssemblyError::InvalidParameter(
            "inertia tensor contains non-finite entries".to_string(),
        ));
    }
    if scale == 0.0 {
        return Ok((
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ));
    }
    let inv_scale = 1.0 / scale;
    let mut m = [
        [
            a[0][0] * inv_scale,
            a[0][1] * inv_scale,
            a[0][2] * inv_scale,
        ],
        [
            a[1][0] * inv_scale,
            a[1][1] * inv_scale,
            a[1][2] * inv_scale,
        ],
        [
            a[2][0] * inv_scale,
            a[2][1] * inv_scale,
            a[2][2] * inv_scale,
        ],
    ];
    symmetrize3(&mut m);
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = m[0][1].abs();
        if m[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = m[0][2].abs();
        }
        if m[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = m[1][2].abs();
        }
        if max_off <= 1e-15 {
            break;
        }

        let mpq = m[p][q];
        let tau = (m[q][q] - m[p][p]) / (2.0 * mpq);
        let t = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;
        let r = 3 - p - q;

        m[p][p] -= t * mpq;
        m[q][q] += t * mpq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        let gpr = m[p][r];
        let gqr = m[q][r];
        let new_pr = c * gpr - s * gqr;
        let new_qr = s * gpr + c * gqr;
        m[p][r] = new_pr;
        m[r][p] = new_pr;
        m[q][r] = new_qr;
        m[r][q] = new_qr;

        let vp = vecs[p];
        let vq = vecs[q];
        vecs[p] = sub3(scale3(vp, c), scale3(vq, s));
        vecs[q] = add3(scale3(vp, s), scale3(vq, c));
    }

    let mut pairs = [
        (m[0][0] * scale, vecs[0]),
        (m[1][1] * scale, vecs[1]),
        (m[2][2] * scale, vecs[2]),
    ];
    pairs.sort_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

    let e0 = normalize3(pairs[0].1, "principal axis 0")?;
    let e1_ortho = sub3(pairs[1].1, scale3(e0, dot3(pairs[1].1, e0)));
    let e1 = normalize3(e1_ortho, "principal axis 1")?;
    let e2 = normalize3(cross3(e0, e1), "principal axis 2")?;
    Ok(([pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2]))
}

pub(crate) fn validate_bbox(
    bbox: ([f64; 3], [f64; 3]),
    label: &str,
) -> Result<([f64; 3], [f64; 3]), AssemblyError> {
    check_finite3(bbox.0, label)?;
    check_finite3(bbox.1, label)?;
    if bbox.0[0] > bbox.1[0] || bbox.0[1] > bbox.1[1] || bbox.0[2] > bbox.1[2] {
        return Err(AssemblyError::InvalidParameter(format!(
            "{label} has inverted bounds ({:?}, {:?})",
            bbox.0, bbox.1
        )));
    }
    Ok(bbox)
}

/// Transforms all 8 corners of `local_bbox` by `(rot, trans)` and returns the tight world AABB.
pub(crate) fn transform_bbox(
    rot: &[[f64; 3]; 3],
    trans: [f64; 3],
    local_bbox: ([f64; 3], [f64; 3]),
) -> ([f64; 3], [f64; 3]) {
    let (bmin, bmax) = local_bbox;
    let mut out_min = [f64::INFINITY; 3];
    let mut out_max = [f64::NEG_INFINITY; 3];
    for &x in &[bmin[0], bmax[0]] {
        for &y in &[bmin[1], bmax[1]] {
            for &z in &[bmin[2], bmax[2]] {
                let p = add3(mul_mat3_vec3(rot, [x, y, z]), trans);
                for k in 0..3 {
                    out_min[k] = out_min[k].min(p[k]);
                    out_max[k] = out_max[k].max(p[k]);
                }
            }
        }
    }
    (out_min, out_max)
}

#[inline]
pub(crate) fn bboxes_overlap_pad(
    a: ([f64; 3], [f64; 3]),
    b: ([f64; 3], [f64; 3]),
    pad: f64,
) -> bool {
    a.0[0] - pad <= b.1[0]
        && a.1[0] + pad >= b.0[0]
        && a.0[1] - pad <= b.1[1]
        && a.1[1] + pad >= b.0[1]
        && a.0[2] - pad <= b.1[2]
        && a.1[2] + pad >= b.0[2]
}

#[inline]
pub(crate) fn aabb_distance_sq(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> f64 {
    let mut sum = 0.0_f64;
    for k in 0..3 {
        let gap = if a.1[k] < b.0[k] {
            b.0[k] - a.1[k]
        } else if b.1[k] < a.0[k] {
            a.0[k] - b.1[k]
        } else {
            0.0
        };
        sum += gap * gap;
    }
    sum
}

/// Converts a proper orthogonal 3x3 matrix `R = R_z(yaw) * R_y(pitch) * R_x(roll)` to `[roll, pitch, yaw]` (radians).
pub(crate) fn rot_to_rpy(rot: &[[f64; 3]; 3]) -> [f64; 3] {
    let sy = -rot[2][0];
    if sy.abs() >= 1.0 - 1e-12 {
        let pitch = if sy > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
        let roll = 0.0;
        let yaw = (-rot[0][1]).atan2(rot[1][1]);
        [canon_f64(roll), canon_f64(pitch), canon_f64(yaw)]
    } else {
        let pitch = sy.clamp(-1.0, 1.0).asin();
        let roll = rot[2][1].atan2(rot[2][2]);
        let yaw = rot[1][0].atan2(rot[0][0]);
        [canon_f64(roll), canon_f64(pitch), canon_f64(yaw)]
    }
}
