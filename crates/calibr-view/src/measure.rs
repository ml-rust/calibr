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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Bounded planar B-Rep face with exact face triangles for minimum distance.
    BoundedPlane {
        /// Point lying on the plane.
        origin: [f64; 3],
        /// Outward unit face normal vector.
        normal: [f64; 3],
        /// Tessellated B-Rep triangles belonging strictly to this face.
        triangles: Vec<[[f64; 3]; 3]>,
    },
    /// Bounded cylindrical B-Rep face with exact axis, radius, axial span, and triangles.
    BoundedCylinder {
        /// Point on the cylinder axis.
        origin: [f64; 3],
        /// Unit cylinder axis direction vector.
        axis: [f64; 3],
        /// Cylinder radius in millimetres.
        radius: f64,
        /// Minimum axial coordinate along `axis` relative to `origin`.
        s_min: f64,
        /// Maximum axial coordinate along `axis` relative to `origin`.
        s_max: f64,
        /// Tessellated B-Rep triangles belonging strictly to this face.
        triangles: Vec<[[f64; 3]; 3]>,
    },
    /// Bounded curved B-Rep face (cone, sphere, torus, or NURBS) with exact triangles.
    SurfacePatch {
        /// Representative point on the face.
        centroid: [f64; 3],
        /// Representative outward normal on the face.
        normal: [f64; 3],
        /// Optional analytic radius (e.g. sphere radius or torus minor radius) in millimetres.
        radius: Option<f64>,
        /// Tessellated B-Rep triangles belonging strictly to this face.
        triangles: Vec<[[f64; 3]; 3]>,
    },
    /// Straight bounded B-Rep line edge `[start, end]` in millimetres.
    EdgeSegment {
        /// Start point in millimetres.
        start: [f64; 3],
        /// End point in millimetres.
        end: [f64; 3],
    },
    /// Circular or arc B-Rep edge with exact center, plane normal, radius, and sampled curve.
    EdgeArc {
        /// Circle/arc center `[x, y, z]` in millimetres.
        center: [f64; 3],
        /// Unit normal of the arc plane.
        normal: [f64; 3],
        /// Circle/arc radius in millimetres.
        radius: f64,
        /// Exact arc length in millimetres.
        length: f64,
        /// Ordered polyline samples along the arc in millimetres.
        points: Vec<[f64; 3]>,
    },
    /// General curved B-Rep edge (ellipse or NURBS) with exact arc length and sampled curve.
    EdgePolyline {
        /// Exact arc length in millimetres.
        length: f64,
        /// Ordered polyline samples along the edge in millimetres.
        points: Vec<[f64; 3]>,
    },
}

/// Complete distance, XYZ delta, angle, radius, and length report returned by [`measure_targets`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasureResult {
    /// Minimum Euclidean distance in millimetres.
    pub min_distance_mm: f64,
    /// Centerline-to-centerline or point-to-axis distance in millimetres when cylindrical/arc.
    pub center_distance_mm: Option<f64>,
    /// Maximum outer-wall distance in millimetres when cylindrical.
    pub max_distance_mm: Option<f64>,
    /// Signed Cartesian delta `secondary_point - primary_point` in millimetres.
    pub delta_xyz_mm: [f64; 3],
    /// Dihedral or axial angle in degrees when measuring faces, cylinders, or edges.
    pub angle_deg: Option<f64>,
    /// Closest anchor point on target `a` in millimetres.
    pub primary_point: [f64; 3],
    /// Closest anchor point on target `b` in millimetres.
    pub secondary_point: [f64; 3],
    /// Radius of target `a` in millimetres when cylindrical, spherical, or circular/arc.
    #[serde(default)]
    pub radius_a_mm: Option<f64>,
    /// Radius of target `b` in millimetres when cylindrical, spherical, or circular/arc.
    #[serde(default)]
    pub radius_b_mm: Option<f64>,
    /// Arc length of target `a` in millimetres when measuring an edge.
    #[serde(default)]
    pub length_a_mm: Option<f64>,
    /// Arc length of target `b` in millimetres when measuring an edge.
    #[serde(default)]
    pub length_b_mm: Option<f64>,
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

/// Inspects a single B-Rep entity (`EdgeSegment`, `EdgeArc`, `EdgePolyline`, `BoundedCylinder`, etc.).
#[must_use]
pub fn measure_single_target(t: &MeasureTarget) -> MeasureResult {
    match t {
        MeasureTarget::Point(p) => MeasureResult {
            min_distance_mm: 0.0,
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: [0.0, 0.0, 0.0],
            angle_deg: None,
            primary_point: *p,
            secondary_point: *p,
            radius_a_mm: None,
            radius_b_mm: None,
            length_a_mm: None,
            length_b_mm: None,
        },
        MeasureTarget::EdgeSegment { start, end } => {
            let delta = sub3(*end, *start);
            let len = norm3(delta);
            MeasureResult {
                min_distance_mm: len,
                center_distance_mm: None,
                max_distance_mm: None,
                delta_xyz_mm: delta,
                angle_deg: None,
                primary_point: *start,
                secondary_point: *end,
                radius_a_mm: None,
                radius_b_mm: None,
                length_a_mm: Some(len),
                length_b_mm: None,
            }
        }
        MeasureTarget::EdgeArc {
            center,
            normal,
            radius,
            length,
            points,
        } => {
            let rim = points.first().copied().unwrap_or_else(|| {
                let n = normalize_or(*normal, [0.0, 0.0, 1.0]);
                let basis = orthonormal_basis(n).0;
                add3(*center, scale3(basis, radius.abs()))
            });
            MeasureResult {
                min_distance_mm: radius.abs(),
                center_distance_mm: Some(radius.abs()),
                max_distance_mm: Some(2.0 * radius.abs()),
                delta_xyz_mm: sub3(rim, *center),
                angle_deg: None,
                primary_point: *center,
                secondary_point: rim,
                radius_a_mm: Some(radius.abs()),
                radius_b_mm: None,
                length_a_mm: Some(length.abs()),
                length_b_mm: None,
            }
        }
        MeasureTarget::EdgePolyline { length, points } => {
            let p0 = points.first().copied().unwrap_or([0.0, 0.0, 0.0]);
            let p1 = points.last().copied().unwrap_or(p0);
            MeasureResult {
                min_distance_mm: length.abs(),
                center_distance_mm: None,
                max_distance_mm: None,
                delta_xyz_mm: sub3(p1, p0),
                angle_deg: None,
                primary_point: p0,
                secondary_point: p1,
                radius_a_mm: None,
                radius_b_mm: None,
                length_a_mm: Some(length.abs()),
                length_b_mm: None,
            }
        }
        MeasureTarget::BoundedCylinder {
            origin,
            axis,
            radius,
            ..
        }
        | MeasureTarget::Cylinder {
            origin,
            axis,
            radius,
        } => {
            let u = normalize_or(*axis, [0.0, 0.0, 1.0]);
            let s_mid = match t {
                MeasureTarget::BoundedCylinder { s_min, s_max, .. } => 0.5 * (*s_min + *s_max),
                _ => 0.0,
            };
            let center_pt = add3(*origin, scale3(u, s_mid));
            let radial = orthonormal_basis(u).0;
            let wall_pt = add3(center_pt, scale3(radial, radius.abs()));
            MeasureResult {
                min_distance_mm: radius.abs(),
                center_distance_mm: Some(radius.abs()),
                max_distance_mm: Some(2.0 * radius.abs()),
                delta_xyz_mm: sub3(wall_pt, center_pt),
                angle_deg: None,
                primary_point: center_pt,
                secondary_point: wall_pt,
                radius_a_mm: Some(radius.abs()),
                radius_b_mm: None,
                length_a_mm: None,
                length_b_mm: None,
            }
        }
        MeasureTarget::BoundedPlane { origin, .. } | MeasureTarget::Plane { origin, .. } => {
            MeasureResult {
                min_distance_mm: 0.0,
                center_distance_mm: None,
                max_distance_mm: None,
                delta_xyz_mm: [0.0, 0.0, 0.0],
                angle_deg: None,
                primary_point: *origin,
                secondary_point: *origin,
                radius_a_mm: None,
                radius_b_mm: None,
                length_a_mm: None,
                length_b_mm: None,
            }
        }
        MeasureTarget::SurfacePatch {
            centroid, radius, ..
        } => MeasureResult {
            min_distance_mm: radius.map_or(0.0, f64::abs),
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: [0.0, 0.0, 0.0],
            angle_deg: None,
            primary_point: *centroid,
            secondary_point: *centroid,
            radius_a_mm: radius.map(f64::abs),
            radius_b_mm: None,
            length_a_mm: None,
            length_b_mm: None,
        },
        MeasureTarget::EdgeLength(len) => MeasureResult {
            min_distance_mm: len.abs(),
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: [len.abs(), 0.0, 0.0],
            angle_deg: None,
            primary_point: [0.0, 0.0, 0.0],
            secondary_point: [len.abs(), 0.0, 0.0],
            radius_a_mm: None,
            radius_b_mm: None,
            length_a_mm: Some(len.abs()),
            length_b_mm: None,
        },
    }
}

/// Evaluates exact minimum, center, and maximum distances, XYZ deltas, radii, lengths, and angles between `a` and `b`.
pub fn measure_targets(a: &MeasureTarget, b: &MeasureTarget) -> MeasureResult {
    match (a, b) {
        (MeasureTarget::Point(pa), MeasureTarget::Point(pb)) => measure_point_point(*pa, *pb),
        (MeasureTarget::Point(p), MeasureTarget::Plane { origin, normal }) => {
            measure_point_plane(*p, *origin, *normal)
        }
        (MeasureTarget::Plane { origin, normal }, MeasureTarget::Point(p)) => {
            swap_result(measure_point_plane(*p, *origin, *normal))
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
        ) => measure_plane_plane(*o1, *n1, *o2, *n2),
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
        ) => measure_cylinder_cylinder(*o1, *a1, *r1, *o2, *a2, *r2),
        (
            MeasureTarget::Point(p),
            MeasureTarget::Cylinder {
                origin,
                axis,
                radius,
            },
        ) => measure_point_cylinder(*p, *origin, *axis, *radius),
        (
            MeasureTarget::Cylinder {
                origin,
                axis,
                radius,
            },
            MeasureTarget::Point(p),
        ) => swap_result(measure_point_cylinder(*p, *origin, *axis, *radius)),
        (
            MeasureTarget::Plane { origin, normal },
            MeasureTarget::Cylinder {
                origin: co,
                axis,
                radius,
            },
        ) => measure_plane_cylinder(*origin, *normal, *co, *axis, *radius),
        (
            MeasureTarget::Cylinder {
                origin: co,
                axis,
                radius,
            },
            MeasureTarget::Plane { origin, normal },
        ) => swap_result(measure_plane_cylinder(
            *origin, *normal, *co, *axis, *radius,
        )),
        (MeasureTarget::EdgeLength(la), MeasureTarget::EdgeLength(lb)) => MeasureResult {
            min_distance_mm: (lb - la).abs(),
            center_distance_mm: None,
            max_distance_mm: None,
            delta_xyz_mm: [lb - la, 0.0, 0.0],
            angle_deg: None,
            primary_point: [0.0, 0.0, 0.0],
            secondary_point: [lb - la, 0.0, 0.0],
            radius_a_mm: None,
            radius_b_mm: None,
            length_a_mm: Some(la.abs()),
            length_b_mm: Some(lb.abs()),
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
                radius_a_mm: None,
                radius_b_mm: None,
                length_a_mm: Some(l),
                length_b_mm: None,
            }
        }
        _ => measure_bounded_brep_targets(a, b),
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
        radius_a_mm: r.radius_b_mm,
        radius_b_mm: r.radius_a_mm,
        length_a_mm: r.length_b_mm,
        length_b_mm: r.length_a_mm,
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
        radius_a_mm: None,
        radius_b_mm: None,
        length_a_mm: None,
        length_b_mm: None,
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
        radius_a_mm: None,
        radius_b_mm: None,
        length_a_mm: None,
        length_b_mm: None,
    }
}

fn measure_plane_plane(o1: [f64; 3], n1: [f64; 3], o2: [f64; 3], n2: [f64; 3]) -> MeasureResult {
    let u1 = normalize_or(n1, [0.0, 0.0, 1.0]);
    let u2 = normalize_or(n2, [0.0, 0.0, 1.0]);
    let cos_ang = dot3(u1, u2).abs().clamp(0.0, 1.0);
    let angle_deg = cos_ang.acos().to_degrees();

    if cos_ang > 1.0 - 1e-9 {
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
            radius_a_mm: None,
            radius_b_mm: None,
            length_a_mm: None,
            length_b_mm: None,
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
        radius_a_mm: None,
        radius_b_mm: None,
        length_a_mm: None,
        length_b_mm: None,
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
        radius_a_mm: Some(r1),
        radius_b_mm: Some(r2),
        length_a_mm: None,
        length_b_mm: None,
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
        radius_a_mm: None,
        radius_b_mm: Some(r),
        length_a_mm: None,
        length_b_mm: None,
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
            radius_a_mm: None,
            radius_b_mm: Some(r),
            length_a_mm: None,
            length_b_mm: None,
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
        radius_a_mm: None,
        radius_b_mm: Some(r),
        length_a_mm: None,
        length_b_mm: None,
    }
}

enum TargetPrim<'a> {
    Point([f64; 3]),
    Tris(&'a [[[f64; 3]; 3]]),
    Polyline(&'a [[f64; 3]]),
    Segment([f64; 3], [f64; 3]),
}

fn target_prim(t: &MeasureTarget) -> Option<TargetPrim<'_>> {
    match t {
        MeasureTarget::Point(p) => Some(TargetPrim::Point(*p)),
        MeasureTarget::BoundedPlane { triangles, .. }
        | MeasureTarget::BoundedCylinder { triangles, .. }
        | MeasureTarget::SurfacePatch { triangles, .. }
            if !triangles.is_empty() =>
        {
            Some(TargetPrim::Tris(triangles))
        }
        MeasureTarget::BoundedPlane { origin, .. }
        | MeasureTarget::Plane { origin, .. }
        | MeasureTarget::BoundedCylinder { origin, .. }
        | MeasureTarget::Cylinder { origin, .. } => Some(TargetPrim::Point(*origin)),
        MeasureTarget::SurfacePatch { centroid, .. } => Some(TargetPrim::Point(*centroid)),
        MeasureTarget::EdgeSegment { start, end } => Some(TargetPrim::Segment(*start, *end)),
        MeasureTarget::EdgeArc { points, .. } | MeasureTarget::EdgePolyline { points, .. }
            if !points.is_empty() =>
        {
            Some(TargetPrim::Polyline(points))
        }
        MeasureTarget::EdgeArc { center, .. } => Some(TargetPrim::Point(*center)),
        MeasureTarget::EdgePolyline { .. } | MeasureTarget::EdgeLength(_) => None,
    }
}

fn target_radius(t: &MeasureTarget) -> Option<f64> {
    match t {
        MeasureTarget::Cylinder { radius, .. }
        | MeasureTarget::BoundedCylinder { radius, .. }
        | MeasureTarget::EdgeArc { radius, .. } => Some(radius.abs()),
        MeasureTarget::SurfacePatch { radius, .. } => radius.map(f64::abs),
        _ => None,
    }
}

fn target_length(t: &MeasureTarget) -> Option<f64> {
    match t {
        MeasureTarget::EdgeSegment { start, end } => Some(norm3(sub3(*end, *start))),
        MeasureTarget::EdgeArc { length, .. }
        | MeasureTarget::EdgePolyline { length, .. }
        | MeasureTarget::EdgeLength(length) => Some(length.abs()),
        _ => None,
    }
}

enum TargetDirKind {
    PlaneNormal([f64; 3]),
    AxisOrLine([f64; 3]),
}

fn target_dir(t: &MeasureTarget) -> Option<TargetDirKind> {
    match t {
        MeasureTarget::Plane { normal, .. }
        | MeasureTarget::BoundedPlane { normal, .. }
        | MeasureTarget::EdgeArc { normal, .. }
        | MeasureTarget::SurfacePatch { normal, .. } => Some(TargetDirKind::PlaneNormal(
            normalize_or(*normal, [0.0, 0.0, 1.0]),
        )),
        MeasureTarget::Cylinder { axis, .. } | MeasureTarget::BoundedCylinder { axis, .. } => Some(
            TargetDirKind::AxisOrLine(normalize_or(*axis, [0.0, 0.0, 1.0])),
        ),
        MeasureTarget::EdgeSegment { start, end } => {
            let d = sub3(*end, *start);
            if norm3(d) > 1e-12 {
                Some(TargetDirKind::AxisOrLine(normalize_or(d, [1.0, 0.0, 0.0])))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn compute_target_pair_angle_deg(a: &MeasureTarget, b: &MeasureTarget) -> Option<f64> {
    match (target_dir(a), target_dir(b)) {
        (Some(TargetDirKind::PlaneNormal(n1)), Some(TargetDirKind::PlaneNormal(n2))) => {
            Some(dot3(n1, n2).abs().clamp(0.0, 1.0).acos().to_degrees())
        }
        (Some(TargetDirKind::AxisOrLine(u1)), Some(TargetDirKind::AxisOrLine(u2))) => {
            Some(dot3(u1, u2).abs().clamp(0.0, 1.0).acos().to_degrees())
        }
        (Some(TargetDirKind::PlaneNormal(n)), Some(TargetDirKind::AxisOrLine(u)))
        | (Some(TargetDirKind::AxisOrLine(u)), Some(TargetDirKind::PlaneNormal(n))) => {
            Some(dot3(n, u).abs().clamp(0.0, 1.0).asin().to_degrees())
        }
        _ => None,
    }
}

fn measure_bounded_brep_targets(a: &MeasureTarget, b: &MeasureTarget) -> MeasureResult {
    let radius_a_mm = target_radius(a);
    let radius_b_mm = target_radius(b);
    let length_a_mm = target_length(a);
    let length_b_mm = target_length(b);
    let angle_deg = compute_target_pair_angle_deg(a, b);

    // Preserve centerline / outer-wall semantics when measuring two cylindrical or circular features.
    let (center_distance_mm, max_distance_mm) = match (a, b) {
        (
            MeasureTarget::BoundedCylinder {
                origin: o1,
                axis: a1,
                radius: r1,
                ..
            }
            | MeasureTarget::Cylinder {
                origin: o1,
                axis: a1,
                radius: r1,
            },
            MeasureTarget::BoundedCylinder {
                origin: o2,
                axis: a2,
                radius: r2,
                ..
            }
            | MeasureTarget::Cylinder {
                origin: o2,
                axis: a2,
                radius: r2,
            },
        ) => {
            let cc = measure_cylinder_cylinder(*o1, *a1, *r1, *o2, *a2, *r2);
            (cc.center_distance_mm, cc.max_distance_mm)
        }
        (
            MeasureTarget::EdgeArc {
                center: c1,
                radius: r1,
                ..
            },
            MeasureTarget::EdgeArc {
                center: c2,
                radius: r2,
                ..
            },
        ) => {
            let cd = norm3(sub3(*c2, *c1));
            (Some(cd), Some(cd + r1.abs() + r2.abs()))
        }
        (
            MeasureTarget::Point(p),
            MeasureTarget::BoundedCylinder {
                origin,
                axis,
                radius,
                ..
            },
        )
        | (
            MeasureTarget::BoundedCylinder {
                origin,
                axis,
                radius,
                ..
            },
            MeasureTarget::Point(p),
        ) => {
            let pc = measure_point_cylinder(*p, *origin, *axis, *radius);
            (pc.center_distance_mm, pc.max_distance_mm)
        }
        (
            MeasureTarget::Plane { origin, normal }
            | MeasureTarget::BoundedPlane { origin, normal, .. },
            MeasureTarget::BoundedCylinder {
                origin: co,
                axis,
                radius,
                ..
            },
        )
        | (
            MeasureTarget::BoundedCylinder {
                origin: co,
                axis,
                radius,
                ..
            },
            MeasureTarget::Plane { origin, normal }
            | MeasureTarget::BoundedPlane { origin, normal, .. },
        ) => {
            let pc = measure_plane_cylinder(*origin, *normal, *co, *axis, *radius);
            (pc.center_distance_mm, pc.max_distance_mm)
        }
        _ => (None, None),
    };

    let (primary_point, secondary_point, min_distance_mm) = match (target_prim(a), target_prim(b)) {
        (Some(pa), Some(pb)) => closest_between_prims(pa, pb),
        _ => ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0),
    };

    MeasureResult {
        min_distance_mm,
        center_distance_mm,
        max_distance_mm,
        delta_xyz_mm: sub3(secondary_point, primary_point),
        angle_deg,
        primary_point,
        secondary_point,
        radius_a_mm,
        radius_b_mm,
        length_a_mm,
        length_b_mm,
    }
}

fn closest_between_prims(a: TargetPrim<'_>, b: TargetPrim<'_>) -> ([f64; 3], [f64; 3], f64) {
    match (a, b) {
        (TargetPrim::Point(pa), TargetPrim::Point(pb)) => (pa, pb, norm3(sub3(pb, pa))),
        (TargetPrim::Point(p), TargetPrim::Segment(s0, s1)) => {
            let q = closest_point_on_segment(p, s0, s1);
            (p, q, norm3(sub3(q, p)))
        }
        (TargetPrim::Segment(s0, s1), TargetPrim::Point(p)) => {
            let q = closest_point_on_segment(p, s0, s1);
            (q, p, norm3(sub3(p, q)))
        }
        (TargetPrim::Point(p), TargetPrim::Polyline(pts)) => {
            let (q, d) = closest_point_on_polyline(p, pts);
            (p, q, d)
        }
        (TargetPrim::Polyline(pts), TargetPrim::Point(p)) => {
            let (q, d) = closest_point_on_polyline(p, pts);
            (q, p, d)
        }
        (TargetPrim::Point(p), TargetPrim::Tris(tris)) => {
            let (q, d) = closest_point_on_tris(p, tris);
            (p, q, d)
        }
        (TargetPrim::Tris(tris), TargetPrim::Point(p)) => {
            let (q, d) = closest_point_on_tris(p, tris);
            (q, p, d)
        }
        (TargetPrim::Segment(a0, a1), TargetPrim::Segment(b0, b1)) => {
            closest_points_segment_segment(a0, a1, b0, b1)
        }
        (TargetPrim::Segment(s0, s1), TargetPrim::Polyline(pts)) => {
            closest_segment_polyline(s0, s1, pts)
        }
        (TargetPrim::Polyline(pts), TargetPrim::Segment(s0, s1)) => {
            let (qb, qa, d) = closest_segment_polyline(s0, s1, pts);
            (qa, qb, d)
        }
        (TargetPrim::Polyline(pa), TargetPrim::Polyline(pb)) => closest_polyline_polyline(pa, pb),
        (TargetPrim::Segment(s0, s1), TargetPrim::Tris(tris)) => closest_segment_tris(s0, s1, tris),
        (TargetPrim::Tris(tris), TargetPrim::Segment(s0, s1)) => {
            let (qb, qa, d) = closest_segment_tris(s0, s1, tris);
            (qa, qb, d)
        }
        (TargetPrim::Polyline(pts), TargetPrim::Tris(tris)) => closest_polyline_tris(pts, tris),
        (TargetPrim::Tris(tris), TargetPrim::Polyline(pts)) => {
            let (qb, qa, d) = closest_polyline_tris(pts, tris);
            (qa, qb, d)
        }
        (TargetPrim::Tris(ta), TargetPrim::Tris(tb)) => closest_tris_tris(ta, tb),
    }
}

fn closest_point_on_segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let ab = sub3(b, a);
    let len2 = dot3(ab, ab);
    if len2 <= 1e-24 {
        return a;
    }
    let t = (dot3(sub3(p, a), ab) / len2).clamp(0.0, 1.0);
    add3(a, scale3(ab, t))
}

fn closest_point_on_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

fn closest_points_segment_segment(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
) -> ([f64; 3], [f64; 3], f64) {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    let (s, t) = if a <= 1e-24 && e <= 1e-24 {
        (0.0, 0.0)
    } else if a <= 1e-24 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-24 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s_val = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };
    let c1 = add3(p1, scale3(d1, s));
    let c2 = add3(p2, scale3(d2, t));
    (c1, c2, norm3(sub3(c2, c1)))
}

fn point_in_triangle_3d(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    let q = closest_point_on_triangle(p, a, b, c);
    norm3(sub3(p, q)) <= 1e-9
}

fn closest_segment_triangle(
    s0: [f64; 3],
    s1: [f64; 3],
    tri: [[f64; 3]; 3],
) -> ([f64; 3], [f64; 3], f64) {
    let [a, b, c] = tri;
    // Check if segment intersects the triangle interior.
    let n = cross3(sub3(b, a), sub3(c, a));
    let n_len = norm3(n);
    if n_len > 1e-18 {
        let dir = sub3(s1, s0);
        let denom = dot3(n, dir);
        if denom.abs() > 1e-18 {
            let t = dot3(sub3(a, s0), n) / denom;
            if (0.0..=1.0).contains(&t) {
                let p_hit = add3(s0, scale3(dir, t));
                if point_in_triangle_3d(p_hit, a, b, c) {
                    return (p_hit, p_hit, 0.0);
                }
            }
        }
    }

    let q0 = closest_point_on_triangle(s0, a, b, c);
    let mut best = (s0, q0, norm3(sub3(q0, s0)));
    let q1 = closest_point_on_triangle(s1, a, b, c);
    let d1 = norm3(sub3(q1, s1));
    if d1 < best.2 {
        best = (s1, q1, d1);
    }
    for (ea, eb) in [(a, b), (b, c), (c, a)] {
        let (ps, pt, d) = closest_points_segment_segment(s0, s1, ea, eb);
        if d < best.2 {
            best = (ps, pt, d);
        }
    }
    best
}

fn closest_triangle_triangle(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> ([f64; 3], [f64; 3], f64) {
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for (ea, eb) in [(t1[0], t1[1]), (t1[1], t1[2]), (t1[2], t1[0])] {
        let (pa, pb, d) = closest_segment_triangle(ea, eb, t2);
        if d < best.2 {
            best = (pa, pb, d);
            if d == 0.0 {
                return best;
            }
        }
    }
    for (ea, eb) in [(t2[0], t2[1]), (t2[1], t2[2]), (t2[2], t2[0])] {
        let (pb, pa, d) = closest_segment_triangle(ea, eb, t1);
        if d < best.2 {
            best = (pa, pb, d);
            if d == 0.0 {
                return best;
            }
        }
    }
    best
}

fn closest_point_on_polyline(p: [f64; 3], pts: &[[f64; 3]]) -> ([f64; 3], f64) {
    if pts.len() == 1 {
        return (pts[0], norm3(sub3(pts[0], p)));
    }
    let mut best = (pts[0], f64::INFINITY);
    for w in pts.windows(2) {
        let q = closest_point_on_segment(p, w[0], w[1]);
        let d = norm3(sub3(q, p));
        if d < best.1 {
            best = (q, d);
        }
    }
    best
}

fn closest_point_on_tris(p: [f64; 3], tris: &[[[f64; 3]; 3]]) -> ([f64; 3], f64) {
    let mut best = ([0.0; 3], f64::INFINITY);
    for &tri in tris {
        let q = closest_point_on_triangle(p, tri[0], tri[1], tri[2]);
        let d = norm3(sub3(q, p));
        if d < best.1 {
            best = (q, d);
        }
    }
    best
}

fn closest_segment_polyline(
    s0: [f64; 3],
    s1: [f64; 3],
    pts: &[[f64; 3]],
) -> ([f64; 3], [f64; 3], f64) {
    if pts.len() == 1 {
        let q = closest_point_on_segment(pts[0], s0, s1);
        return (q, pts[0], norm3(sub3(pts[0], q)));
    }
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for w in pts.windows(2) {
        let (pa, pb, d) = closest_points_segment_segment(s0, s1, w[0], w[1]);
        if d < best.2 {
            best = (pa, pb, d);
        }
    }
    best
}

fn closest_polyline_polyline(pa: &[[f64; 3]], pb: &[[f64; 3]]) -> ([f64; 3], [f64; 3], f64) {
    if pa.len() == 1 {
        let (qb, d) = closest_point_on_polyline(pa[0], pb);
        return (pa[0], qb, d);
    }
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for wa in pa.windows(2) {
        let (qa, qb, d) = closest_segment_polyline(wa[0], wa[1], pb);
        if d < best.2 {
            best = (qa, qb, d);
        }
    }
    best
}

fn closest_segment_tris(
    s0: [f64; 3],
    s1: [f64; 3],
    tris: &[[[f64; 3]; 3]],
) -> ([f64; 3], [f64; 3], f64) {
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for &tri in tris {
        let (pa, pb, d) = closest_segment_triangle(s0, s1, tri);
        if d < best.2 {
            best = (pa, pb, d);
            if d == 0.0 {
                return best;
            }
        }
    }
    best
}

fn closest_polyline_tris(pts: &[[f64; 3]], tris: &[[[f64; 3]; 3]]) -> ([f64; 3], [f64; 3], f64) {
    if pts.len() == 1 {
        let (q, d) = closest_point_on_tris(pts[0], tris);
        return (pts[0], q, d);
    }
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for w in pts.windows(2) {
        let (pa, pb, d) = closest_segment_tris(w[0], w[1], tris);
        if d < best.2 {
            best = (pa, pb, d);
            if d == 0.0 {
                return best;
            }
        }
    }
    best
}

fn closest_tris_tris(ta: &[[[f64; 3]; 3]], tb: &[[[f64; 3]; 3]]) -> ([f64; 3], [f64; 3], f64) {
    let mut best = ([0.0; 3], [0.0; 3], f64::INFINITY);
    for &tri_a in ta {
        for &tri_b in tb {
            let (pa, pb, d) = closest_triangle_triangle(tri_a, tri_b);
            if d < best.2 {
                best = (pa, pb, d);
                if d == 0.0 {
                    return best;
                }
            }
        }
    }
    best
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

    #[test]
    fn measure_exact_brep_face_edge_cylinder_and_arc_queries() {
        // 1. BoundedPlane vs BoundedPlane: parallel squares offset diagonally.
        let quad_z0 = vec![
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
            [[0.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
        ];
        let quad_z5_offset = vec![
            [[13.0, 0.0, 4.0], [23.0, 0.0, 4.0], [23.0, 10.0, 4.0]],
            [[13.0, 0.0, 4.0], [23.0, 10.0, 4.0], [13.0, 10.0, 4.0]],
        ];
        let bp_a = MeasureTarget::BoundedPlane {
            origin: [5.0, 5.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            triangles: quad_z0,
        };
        let bp_b = MeasureTarget::BoundedPlane {
            origin: [18.0, 5.0, 4.0],
            normal: [0.0, 0.0, -1.0],
            triangles: quad_z5_offset,
        };
        let ff = measure_targets(&bp_a, &bp_b);
        // Nearest pair is (10, y, 0) to (13, y, 4): sqrt(3^2 + 4^2) = 5 mm!
        assert!((ff.min_distance_mm - 5.0).abs() < 1e-9);
        assert!((ff.angle_deg.unwrap_or(-1.0) - 0.0).abs() < 1e-9);

        // 2. BoundedPlane vs EdgeSegment: exact closest point from skewed segment to bounded plane.
        let seg = MeasureTarget::EdgeSegment {
            start: [2.0, 5.0, 6.0],
            end: [2.0, 5.0, 14.0],
        };
        let fe = measure_targets(&bp_a, &seg);
        assert!((fe.min_distance_mm - 6.0).abs() < 1e-9);
        assert!((fe.angle_deg.unwrap_or(-1.0) - 90.0).abs() < 1e-9);
        assert!((fe.length_b_mm.unwrap_or(-1.0) - 8.0).abs() < 1e-9);

        // 3. EdgeSegment vs EdgeSegment: skew edges in 3D space (min distance = 7 mm, angle = 90 deg).
        let seg_x = MeasureTarget::EdgeSegment {
            start: [0.0, 0.0, 0.0],
            end: [10.0, 0.0, 0.0],
        };
        let seg_y = MeasureTarget::EdgeSegment {
            start: [4.0, -5.0, 7.0],
            end: [4.0, 5.0, 7.0],
        };
        let ee = measure_targets(&seg_x, &seg_y);
        assert!((ee.min_distance_mm - 7.0).abs() < 1e-9);
        assert!((ee.angle_deg.unwrap_or(-1.0) - 90.0).abs() < 1e-9);
        assert!((ee.length_a_mm.unwrap_or(-1.0) - 10.0).abs() < 1e-9);
        assert!((ee.length_b_mm.unwrap_or(-1.0) - 10.0).abs() < 1e-9);

        // 4. Single-target inspection on BoundedCylinder & EdgeArc surfaces exact radius & length.
        let bcyl = MeasureTarget::BoundedCylinder {
            origin: [0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            radius: 12.5,
            s_min: 0.0,
            s_max: 20.0,
            triangles: vec![[[12.5, 0.0, 0.0], [0.0, 12.5, 0.0], [12.5, 0.0, 20.0]]],
        };
        let cyl_single = measure_single_target(&bcyl);
        assert!((cyl_single.radius_a_mm.unwrap_or(-1.0) - 12.5).abs() < 1e-9);

        let arc = MeasureTarget::EdgeArc {
            center: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            radius: 8.0,
            length: std::f64::consts::PI * 8.0,
            points: vec![[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [-8.0, 0.0, 0.0]],
        };
        let arc_single = measure_single_target(&arc);
        assert!((arc_single.radius_a_mm.unwrap_or(-1.0) - 8.0).abs() < 1e-9);
        assert!((arc_single.length_a_mm.unwrap_or(-1.0) - std::f64::consts::PI * 8.0).abs() < 1e-9);
    }
}
