//! Exact CAD measurement queries (point, plane, cylinder, edge length) and shop formatting.

use serde::{Deserialize, Serialize};

use crate::camera::{add3, cross3, dot3, norm3, normalize_or, orthonormal_basis, scale3, sub3};

const MM_PER_INCH: f64 = 25.4;

/// Display precision and unit system for CAD measurement callouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MeasurePrecision {
    /// Millimetres with explicit fractional decimal places (default `3` for micron precision).
    Millimetre(u8),
    /// Decimal inches with explicit fractional decimal places (`4` for `0.0001 in` shop standard).
    Inch(u8),
}

impl Default for MeasurePrecision {
    #[inline]
    fn default() -> Self {
        Self::Millimetre(3)
    }
}

impl MeasurePrecision {
    /// Micron millimetre precision (`0.001 mm`).
    #[inline]
    pub const fn micron() -> Self {
        Self::Millimetre(3)
    }

    /// Four-decimal shop inch precision (`0.0001 in`).
    #[inline]
    pub const fn shop_inch() -> Self {
        Self::Inch(4)
    }
}

/// Geometric target operand accepted by [`measure_targets`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MeasureTarget {
    /// Exact 3D point or B-Rep vertex position in millimetres.
    Point([f64; 3]),
    /// Infinite oriented plane `(origin, normal)` in millimetres.
    Plane {
        /// Point lying on the plane.
        origin: [f64; 3],
        /// Plane normal vector.
        normal: [f64; 3],
    },
    /// Infinite circular cylinder `(origin, axis, radius)` in millimetres.
    Cylinder {
        /// Point on the cylinder axis.
        origin: [f64; 3],
        /// Cylinder axis direction vector.
        axis: [f64; 3],
        /// Cylinder radius in millimetres.
        radius: f64,
    },
    /// Measured arc length of a B-Rep edge in millimetres.
    EdgeLength(f64),
}

/// Complete distance, XYZ delta, and angle report returned by [`measure_targets`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasureResult {
    /// Minimum Euclidean distance in millimetres.
    pub min_distance_mm: f64,
    /// Centerline-to-centerline or point-to-axis distance in millimetres when cylindrical.
    pub center_distance_mm: Option<f64>,
    /// Maximum outer-wall distance in millimetres when cylindrical.
    pub max_distance_mm: Option<f64>,
    /// Signed Cartesian delta `secondary_point - primary_point` in millimetres.
    pub delta_xyz_mm: [f64; 3],
    /// Dihedral or axial angle in degrees when measuring planes or cylinders.
    pub angle_deg: Option<f64>,
    /// Closest anchor point on target `a` in millimetres.
    pub primary_point: [f64; 3],
    /// Closest anchor point on target `b` in millimetres.
    pub secondary_point: [f64; 3],
}

/// Formats a millimetre distance `mm` using `precision` (e.g. `"12.346 mm"` or `"1.0000 in"`).
pub fn format_distance(mm: f64, precision: MeasurePrecision) -> String {
    match precision {
        MeasurePrecision::Millimetre(dp) => {
            let places = usize::from(dp.min(9));
            format!("{mm:.places$} mm")
        }
        MeasurePrecision::Inch(dp) => {
            let places = usize::from(dp.min(9));
            let inches = mm / MM_PER_INCH;
            format!("{inches:.places$} in")
        }
    }
}

/// Evaluates exact minimum, center, and maximum distances, XYZ deltas, and angles between `a` and `b`.
pub fn measure_targets(a: &MeasureTarget, b: &MeasureTarget) -> MeasureResult {
    match (*a, *b) {
        (MeasureTarget::Point(pa), MeasureTarget::Point(pb)) => measure_point_point(pa, pb),
        (MeasureTarget::Point(p), MeasureTarget::Plane { origin, normal }) => {
            measure_point_plane(p, origin, normal)
        }
        (MeasureTarget::Plane { origin, normal }, MeasureTarget::Point(p)) => {
            swap_result(measure_point_plane(p, origin, normal))
        }
        (
            MeasureTarget::Plane {
                origin: o1,
                normal: n1,
            },
            MeasureTarget::Plane {
                origin: o2,
                normal: n2,
            },
        ) => measure_plane_plane(o1, n1, o2, n2),
        (
            MeasureTarget::Cylinder {
                origin: o1,
                axis: a1,
                radius: r1,
            },
            MeasureTarget::Cylinder {
                origin: o2,
                axis: a2,
                radius: r2,
            },
        ) => measure_cylinder_cylinder(o1, a1, r1, o2, a2, r2),
        (
            MeasureTarget::Point(p),
            MeasureTarget::Cylinder {
                origin,
                axis,
                radius,
            },
        ) => measure_point_cylinder(p, origin, axis, radius),
        (
            MeasureTarget::Cylinder {
                origin,
                axis,
                radius,
            },
            MeasureTarget::Point(p),
        ) => swap_result(measure_point_cylinder(p, origin, axis, radius)),
        (
            MeasureTarget::Plane { origin, normal },
            MeasureTarget::Cylinder {
                origin: co,
                axis,
                radius,
            },
        ) => measure_plane_cylinder(origin, normal, co, axis, radius),
        (
            MeasureTarget::Cylinder {
                origin: co,
                axis,
                radius,
            },
            MeasureTarget::Plane { origin, normal },
        ) => swap_result(measure_plane_cylinder(origin, normal, co, axis, radius)),
        (MeasureTarget::EdgeLength(la), MeasureTarget::EdgeLength(lb)) => MeasureResult {
            min_distance_mm: (lb - la).abs(),
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: [lb - la, 0.0, 0.0],
            angle_deg: None,
            primary_point: [0.0, 0.0, 0.0],
            secondary_point: [lb - la, 0.0, 0.0],
        },
        (MeasureTarget::EdgeLength(len), _) | (_, MeasureTarget::EdgeLength(len)) => {
            let l = len.abs();
            MeasureResult {
                min_distance_mm: l,
                center_distance_mm: None,
                max_distance_mm: None,
                delta_xyz_mm: [l, 0.0, 0.0],
                angle_deg: None,
                primary_point: [0.0, 0.0, 0.0],
                secondary_point: [l, 0.0, 0.0],
            }
        }
    }
}

fn swap_result(r: MeasureResult) -> MeasureResult {
    MeasureResult {
        min_distance_mm: r.min_distance_mm,
        center_distance_mm: r.center_distance_mm,
        max_distance_mm: r.max_distance_mm,
        delta_xyz_mm: [-r.delta_xyz_mm[0], -r.delta_xyz_mm[1], -r.delta_xyz_mm[2]],
        angle_deg: r.angle_deg,
        primary_point: r.secondary_point,
        secondary_point: r.primary_point,
    }
}

fn measure_point_point(pa: [f64; 3], pb: [f64; 3]) -> MeasureResult {
    let delta = sub3(pb, pa);
    MeasureResult {
        min_distance_mm: norm3(delta),
        center_distance_mm: None,
        max_distance_mm: None,
        delta_xyz_mm: delta,
        angle_deg: None,
        primary_point: pa,
        secondary_point: pb,
    }
}

fn measure_point_plane(p: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> MeasureResult {
    let n = normalize_or(normal, [0.0, 0.0, 1.0]);
    let signed = dot3(sub3(p, origin), n);
    let q = sub3(p, scale3(n, signed));
    let delta = sub3(q, p);
    MeasureResult {
        min_distance_mm: signed.abs(),
        center_distance_mm: None,
        max_distance_mm: None,
        delta_xyz_mm: delta,
        angle_deg: None,
        primary_point: p,
        secondary_point: q,
    }
}

fn measure_plane_plane(o1: [f64; 3], n1: [f64; 3], o2: [f64; 3], n2: [f64; 3]) -> MeasureResult {
    let u1 = normalize_or(n1, [0.0, 0.0, 1.0]);
    let u2 = normalize_or(n2, [0.0, 0.0, 1.0]);
    let cos_ang = dot3(u1, u2).clamp(-1.0, 1.0);
    let angle_deg = cos_ang.acos().to_degrees();

    if cos_ang.abs() > 1.0 - 1e-9 {
        let signed = dot3(sub3(o2, o1), u1);
        let secondary = add3(o1, scale3(u1, signed));
        let delta = sub3(secondary, o1);
        return MeasureResult {
            min_distance_mm: signed.abs(),
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: delta,
            angle_deg: Some(angle_deg),
            primary_point: o1,
            secondary_point: secondary,
        };
    }

    let denom = 1.0 - cos_ang * cos_ang;
    let d1 = dot3(o1, u1);
    let d2 = dot3(o2, u2);
    let a1 = (d1 - cos_ang * d2) / denom;
    let a2 = (d2 - cos_ang * d1) / denom;
    let p0 = add3(scale3(u1, a1), scale3(u2, a2));
    let line_dir = cross3(u1, u2);
    let line_sq = dot3(line_dir, line_dir).max(1e-24);
    let mid = scale3(add3(o1, o2), 0.5);
    let t = dot3(sub3(mid, p0), line_dir) / line_sq;
    let p_int = add3(p0, scale3(line_dir, t));

    MeasureResult {
        min_distance_mm: 0.0,
        center_distance_mm: None,
        max_distance_mm: None,
        delta_xyz_mm: [0.0, 0.0, 0.0],
        angle_deg: Some(angle_deg),
        primary_point: p_int,
        secondary_point: p_int,
    }
}

fn measure_cylinder_cylinder(
    o1: [f64; 3],
    a1: [f64; 3],
    r1: f64,
    o2: [f64; 3],
    a2: [f64; 3],
    r2: f64,
) -> MeasureResult {
    let u1 = normalize_or(a1, [0.0, 0.0, 1.0]);
    let u2 = normalize_or(a2, [0.0, 0.0, 1.0]);
    let r1 = r1.abs();
    let r2 = r2.abs();

    let w0 = sub3(o1, o2);
    let b = dot3(u1, u2);
    let d = dot3(u1, w0);
    let e = dot3(u2, w0);
    let denom = 1.0 - b * b;

    let (c1, c2) = if denom <= 1e-12 {
        (o1, add3(o2, scale3(u2, e)))
    } else {
        let t1 = (b * e - d) / denom;
        let t2 = (e - b * d) / denom;
        (add3(o1, scale3(u1, t1)), add3(o2, scale3(u2, t2)))
    };

    let center_vec = sub3(c2, c1);
    let center_dist = norm3(center_vec);
    let radial_dir = normalize_or(center_vec, orthonormal_basis(u1).0);
    let angle_deg = b.abs().clamp(0.0, 1.0).acos().to_degrees();

    let min_dist = if center_dist <= 1e-12 {
        (r1 - r2).abs()
    } else if center_dist >= r1 + r2 {
        center_dist - r1 - r2
    } else if center_dist + r1.min(r2) < r1.max(r2) {
        (r1.max(r2) - r1.min(r2) - center_dist).max(0.0)
    } else {
        0.0
    };

    let (primary, secondary) = if center_dist >= r1 + r2 {
        (
            add3(c1, scale3(radial_dir, r1)),
            sub3(c2, scale3(radial_dir, r2)),
        )
    } else {
        (c1, c2)
    };

    MeasureResult {
        min_distance_mm: min_dist,
        center_distance_mm: Some(center_dist),
        max_distance_mm: Some(center_dist + r1 + r2),
        delta_xyz_mm: sub3(secondary, primary),
        angle_deg: Some(angle_deg),
        primary_point: primary,
        secondary_point: secondary,
    }
}

fn measure_point_cylinder(
    p: [f64; 3],
    origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
) -> MeasureResult {
    let u = normalize_or(axis, [0.0, 0.0, 1.0]);
    let r = radius.abs();
    let proj = add3(origin, scale3(u, dot3(sub3(p, origin), u)));
    let radial_vec = sub3(p, proj);
    let axis_dist = norm3(radial_vec);
    let dir = normalize_or(radial_vec, orthonormal_basis(u).0);
    let wall_pt = add3(proj, scale3(dir, r));

    MeasureResult {
        min_distance_mm: (axis_dist - r).abs(),
        center_distance_mm: Some(axis_dist),
        max_distance_mm: Some(axis_dist + r),
        delta_xyz_mm: sub3(wall_pt, p),
        angle_deg: None,
        primary_point: p,
        secondary_point: wall_pt,
    }
}

fn measure_plane_cylinder(
    origin: [f64; 3],
    normal: [f64; 3],
    cyl_origin: [f64; 3],
    axis: [f64; 3],
    radius: f64,
) -> MeasureResult {
    let n = normalize_or(normal, [0.0, 0.0, 1.0]);
    let u = normalize_or(axis, [0.0, 0.0, 1.0]);
    let r = radius.abs();
    let sin_ang = dot3(n, u).abs().clamp(0.0, 1.0);
    let angle_deg = sin_ang.asin().to_degrees();

    if sin_ang <= 1e-9 {
        let signed = dot3(sub3(cyl_origin, origin), n);
        let center_dist = signed.abs();
        let min_dist = (center_dist - r).max(0.0);
        let sign = if signed >= 0.0 { 1.0 } else { -1.0 };
        let on_plane = sub3(cyl_origin, scale3(n, signed));
        let on_cyl = sub3(cyl_origin, scale3(n, sign * r.min(center_dist)));
        return MeasureResult {
            min_distance_mm: min_dist,
            center_distance_mm: Some(center_dist),
            max_distance_mm: Some(center_dist + r),
            delta_xyz_mm: sub3(on_cyl, on_plane),
            angle_deg: Some(0.0),
            primary_point: on_plane,
            secondary_point: on_cyl,
        };
    }

    let denom = dot3(n, u);
    let t = dot3(sub3(origin, cyl_origin), n) / denom;
    let p_hit = add3(cyl_origin, scale3(u, t));
    MeasureResult {
        min_distance_mm: 0.0,
        center_distance_mm: Some(0.0),
        max_distance_mm: Some(r),
        delta_xyz_mm: [0.0, 0.0, 0.0],
        angle_deg: Some(angle_deg),
        primary_point: p_hit,
        secondary_point: p_hit,
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_1_SQRT_2;

    use super::*;

    #[test]
    fn measure_point_cylinder_dihedral_and_shop_formatting() {
        // Point-point exact XYZ delta.
        let p_res = measure_targets(
            &MeasureTarget::Point([1.0, 2.0, 3.0]),
            &MeasureTarget::Point([4.0, 6.0, 3.0]),
        );
        assert!((p_res.min_distance_mm - 5.0).abs() < 1e-12);
        assert!((p_res.delta_xyz_mm[0] - 3.0).abs() < 1e-12);
        assert!((p_res.delta_xyz_mm[1] - 4.0).abs() < 1e-12);
        assert!(p_res.delta_xyz_mm[2].abs() < 1e-12);

        // Parallel cylinders 20 mm apart, r1 = 3 mm, r2 = 5 mm -> min 12, center 20, max 28.
        let c1 = MeasureTarget::Cylinder {
            origin: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius: 3.0,
        };
        let c2 = MeasureTarget::Cylinder {
            origin: [20.0, 0.0, 10.0],
            axis: [0.0, 0.0, 1.0],
            radius: 5.0,
        };
        let c_res = measure_targets(&c1, &c2);
        assert!((c_res.min_distance_mm - 12.0).abs() < 1e-12);
        assert!((c_res.center_distance_mm.unwrap_or(-1.0) - 20.0).abs() < 1e-12);
        assert!((c_res.max_distance_mm.unwrap_or(-1.0) - 28.0).abs() < 1e-12);

        // Dihedral angles: 90 deg and 45 deg.
        let p_z = MeasureTarget::Plane {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };
        let p_x = MeasureTarget::Plane {
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        };
        let p_45 = MeasureTarget::Plane {
            origin: [0.0, 0.0, 0.0],
            normal: [FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2],
        };
        let deg_90 = measure_targets(&p_z, &p_x).angle_deg.unwrap_or(-1.0);
        let deg_45 = measure_targets(&p_z, &p_45).angle_deg.unwrap_or(-1.0);
        assert!((deg_90 - 90.0).abs() < 1e-10);
        assert!((deg_45 - 45.0).abs() < 1e-10);

        // Shop precision formatting.
        assert_eq!(
            format_distance(25.4, MeasurePrecision::Inch(4)),
            "1.0000 in"
        );
        assert_eq!(
            format_distance(0.00254, MeasurePrecision::Inch(4)),
            "0.0001 in"
        );
        assert_eq!(
            format_distance(12.3456, MeasurePrecision::Millimetre(3)),
            "12.346 mm"
        );
    }
}
