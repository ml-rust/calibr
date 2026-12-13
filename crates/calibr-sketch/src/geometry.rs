//! 2D sketch plane, point/segment geometry primitives, and canonical `Sketch2d` container.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cadr::nurbs::NurbsCurve2d;
use serde::{Deserialize, Serialize};

use crate::constraints::{SketchConstraint, SketchConstraintEntry, validate_constraint};
use crate::error::SketchError;
use crate::ids::{
    PointHandle, SketchConstraintId, SketchEntityRef, SketchPointId, SketchSegmentId,
};
use crate::projection::ProjectedEdgeRef;

pub(crate) const DEGEN_LEN_TOL: f64 = 1e-12;
const AXIS_ORTHO_TOL: f64 = 1e-9;

#[inline]
pub(crate) fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
pub(crate) fn check_finite2(v: [f64; 2], label: &str) -> Result<(), SketchError> {
    if v[0].is_finite() && v[1].is_finite() {
        Ok(())
    } else {
        Err(SketchError::DegenerateGeometry(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

#[inline]
fn check_finite3(v: [f64; 3], label: &str) -> Result<(), SketchError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(SketchError::DegenerateGeometry(format!(
            "{label} has non-finite coordinates"
        )))
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn normalize3(v: [f64; 3], label: &str) -> Result<[f64; 3], SketchError> {
    check_finite3(v, label)?;
    let len = norm3(v);
    if !len.is_finite() || len <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(format!(
            "{label} has zero length"
        )));
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

/// Orthonormal 3D plane basis `(origin, u_axis, v_axis)` hosting a 2D sketch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchPlane {
    /// 3D origin point corresponding to sketch coordinates `[0.0, 0.0]`.
    pub origin: [f64; 3],
    /// Unit in-plane horizontal axis (`+u`).
    pub u_axis: [f64; 3],
    /// Unit in-plane vertical axis (`+v`), orthogonal to `u_axis`.
    pub v_axis: [f64; 3],
}

impl SketchPlane {
    /// Returns the global XY sketch plane at the origin.
    #[inline]
    pub const fn xy() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 1.0, 0.0],
        }
    }

    /// Returns the global XZ sketch plane at the origin (`u = +X`, `v = +Z`).
    #[inline]
    pub const fn xz() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            u_axis: [1.0, 0.0, 0.0],
            v_axis: [0.0, 0.0, 1.0],
        }
    }

    /// Returns the global YZ sketch plane at the origin (`u = +Y`, `v = +Z`).
    #[inline]
    pub const fn yz() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            u_axis: [0.0, 1.0, 0.0],
            v_axis: [0.0, 0.0, 1.0],
        }
    }

    /// Builds and validates a [`SketchPlane`] from `origin` and orthogonal `(u_axis, v_axis)`.
    pub fn from_origin_axes(
        origin: [f64; 3],
        u_axis: [f64; 3],
        v_axis: [f64; 3],
    ) -> Result<Self, SketchError> {
        check_finite3(origin, "sketch plane origin")?;
        let u = normalize3(u_axis, "sketch plane u_axis")?;
        let v_raw = normalize3(v_axis, "sketch plane v_axis")?;
        let ortho_dot = dot3(u, v_raw);
        if ortho_dot.abs() > AXIS_ORTHO_TOL {
            return Err(SketchError::DegenerateGeometry(format!(
                "sketch plane axes are not orthogonal (dot = {ortho_dot:.3e})"
            )));
        }
        let n = normalize3(cross3(u, v_raw), "sketch plane normal")?;
        let v = normalize3(cross3(n, u), "sketch plane v_axis")?;
        Ok(Self {
            origin,
            u_axis: u,
            v_axis: v,
        })
    }

    /// Returns the unit plane normal `u_axis x v_axis`.
    #[inline]
    pub fn normal(&self) -> [f64; 3] {
        let c = cross3(self.u_axis, self.v_axis);
        let len = norm3(c);
        if len > 0.0 {
            [c[0] / len, c[1] / len, c[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    /// Orthogonally projects a 3D world point onto sketch coordinates `[u, v]`.
    #[inline]
    pub fn project_point(&self, point: [f64; 3]) -> [f64; 2] {
        let rel = [
            point[0] - self.origin[0],
            point[1] - self.origin[1],
            point[2] - self.origin[2],
        ];
        [dot3(rel, self.u_axis), dot3(rel, self.v_axis)]
    }

    /// Lifts a 2D sketch point `[u, v]` onto the 3D sketch plane.
    #[inline]
    pub fn lift_point(&self, uv: [f64; 2]) -> [f64; 3] {
        [
            self.origin[0] + uv[0] * self.u_axis[0] + uv[1] * self.v_axis[0],
            self.origin[1] + uv[0] * self.u_axis[1] + uv[1] * self.v_axis[1],
            self.origin[2] + uv[0] * self.u_axis[2] + uv[1] * self.v_axis[2],
        ]
    }
}

impl Default for SketchPlane {
    fn default() -> Self {
        Self::xy()
    }
}

/// Standalone 2D point entity inside a [`Sketch2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchPoint2 {
    /// Unique point identifier.
    pub id: SketchPointId,
    /// Coordinates `[u, v]` in sketch plane space.
    pub xy: [f64; 2],
    /// When `true`, coordinates remain constant during constraint solving.
    pub fixed: bool,
    /// When `true`, this point is construction-only reference geometry.
    pub is_construction: bool,
}

mod nurbs_curve_serde {
    use cadr::nurbs::NurbsCurve2d;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct NurbsCurve2dDto {
        degree: usize,
        knots: Vec<f64>,
        ctrl_pts: Vec<[f64; 3]>,
    }

    pub fn serialize<S>(curve: &NurbsCurve2d, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let dto = NurbsCurve2dDto {
            degree: curve.degree(),
            knots: curve.knots().to_vec(),
            ctrl_pts: curve.control_points().to_vec(),
        };
        dto.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<NurbsCurve2d, D::Error>
    where
        D: Deserializer<'de>,
    {
        let dto = NurbsCurve2dDto::deserialize(deserializer)?;
        NurbsCurve2d::new(dto.degree, dto.knots, dto.ctrl_pts).map_err(serde::de::Error::custom)
    }
}

/// 2D curve or line geometry carried by a [`SketchSegment2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SketchSegmentKind {
    /// Straight line segment between `start` and `end`.
    Line {
        /// Start endpoint `[u, v]`.
        start: [f64; 2],
        /// End endpoint `[u, v]`.
        end: [f64; 2],
    },
    /// Circular arc centered at `center` with `radius` and signed `sweep` (`0 < |sweep| <= TAU`).
    Arc {
        /// Circle center `[u, v]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
        /// Start angle in radians measured from `+u` toward `+v`.
        start_angle: f64,
        /// Signed angular sweep in radians (`0 < |sweep| <= TAU`).
        sweep: f64,
    },
    /// Full closed circle centered at `center` with positive `radius`.
    Circle {
        /// Circle center `[u, v]`.
        center: [f64; 2],
        /// Positive radius.
        radius: f64,
    },
    /// Clamped 2D rational B-spline (NURBS) curve segment.
    Nurbs(#[serde(with = "nurbs_curve_serde")] NurbsCurve2d),
    /// Full closed ellipse centered at `center` with major-axis endpoint `major_end`
    /// and positive semi-minor radius `minor_radius`.
    Ellipse {
        /// Ellipse center `[u, v]`.
        center: [f64; 2],
        /// Endpoint of the positive semi-major axis (`a = dist(center, major_end)`).
        major_end: [f64; 2],
        /// Positive semi-minor radius perpendicular to the major axis.
        minor_radius: f64,
    },
    /// Straight obround slot connecting semicircular end centers `center_a` and `center_b`
    /// with positive end `radius`.
    Slot {
        /// First semicircular end center `[u, v]`.
        center_a: [f64; 2],
        /// Second semicircular end center `[u, v]`.
        center_b: [f64; 2],
        /// Positive radius of the semicircular ends (half-width of the slot).
        radius: f64,
    },
    /// Regular closed N-gon centered at `center` with circumradius `radius`, `sides >= 3`,
    /// and initial vertex angle `rotation` in radians from `+u` toward `+v`.
    Polygon {
        /// Polygon center `[u, v]`.
        center: [f64; 2],
        /// Positive circumradius.
        radius: f64,
        /// Number of polygon sides (`sides >= 3`).
        sides: u32,
        /// Rotation angle of vertex 0 in radians measured from `+u` toward `+v`.
        rotation: f64,
    },
}

impl SketchSegmentKind {
    /// Validates finiteness and non-degeneracy of the segment geometry.
    pub fn validate(&self) -> Result<(), SketchError> {
        match self {
            Self::Line { start, end } => {
                check_finite2(*start, "line start")?;
                check_finite2(*end, "line end")?;
                let len = dist2(*start, *end);
                if !len.is_finite() || len <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "line segment has degenerate length {len}"
                    )));
                }
                Ok(())
            }
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                check_finite2(*center, "arc center")?;
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "arc radius must be finite and positive, got {radius}"
                    )));
                }
                if !start_angle.is_finite()
                    || !sweep.is_finite()
                    || sweep.abs() <= DEGEN_LEN_TOL
                    || sweep.abs() > TAU + 1e-12
                {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "arc sweep must satisfy 0 < |sweep| <= TAU, got {sweep}"
                    )));
                }
                Ok(())
            }
            Self::Circle { center, radius } => {
                check_finite2(*center, "circle center")?;
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "circle radius must be finite and positive, got {radius}"
                    )));
                }
                Ok(())
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                if !t0.is_finite() || !t1.is_finite() || t0 >= t1 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "NURBS curve has invalid domain ({t0}, {t1})"
                    )));
                }
                let p0 = nc
                    .eval(t0)
                    .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                let p1 = nc
                    .eval(t1)
                    .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                check_finite2(p0, "NURBS start")?;
                check_finite2(p1, "NURBS end")?;
                Ok(())
            }
            Self::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                check_finite2(*center, "ellipse center")?;
                check_finite2(*major_end, "ellipse major_end")?;
                let semi_major = dist2(*center, *major_end);
                if !semi_major.is_finite() || semi_major <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "ellipse semi-major axis must be finite and positive, got {semi_major}"
                    )));
                }
                if !minor_radius.is_finite() || *minor_radius <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "ellipse minor_radius must be finite and positive, got {minor_radius}"
                    )));
                }
                Ok(())
            }
            Self::Slot {
                center_a,
                center_b,
                radius,
            } => {
                check_finite2(*center_a, "slot center_a")?;
                check_finite2(*center_b, "slot center_b")?;
                let span = dist2(*center_a, *center_b);
                if !span.is_finite() || span <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "slot center spacing must be finite and positive, got {span}"
                    )));
                }
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "slot radius must be finite and positive, got {radius}"
                    )));
                }
                Ok(())
            }
            Self::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                check_finite2(*center, "polygon center")?;
                if !radius.is_finite() || *radius <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon radius must be finite and positive, got {radius}"
                    )));
                }
                if *sides < 3 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon requires sides >= 3, got {sides}"
                    )));
                }
                if !rotation.is_finite() {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon rotation must be finite, got {rotation}"
                    )));
                }
                let side_len = 2.0 * radius * (PI / (*sides as f64)).sin();
                if !side_len.is_finite() || side_len <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon side length is degenerate: {side_len}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Evaluates the segment at normalized parameter `t` in `[0.0, 1.0]`.
    pub fn eval(&self, t: f64) -> Result<[f64; 2], SketchError> {
        if !t.is_finite() {
            return Err(SketchError::DegenerateGeometry(format!(
                "segment parameter must be finite, got {t}"
            )));
        }
        match self {
            Self::Line { start, end } => Ok([
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
            ]),
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let ang = start_angle + t * sweep;
                let (s, c) = ang.sin_cos();
                Ok([center[0] + radius * c, center[1] + radius * s])
            }
            Self::Circle { center, radius } => {
                let ang = t * TAU;
                let (s, c) = ang.sin_cos();
                Ok([center[0] + radius * c, center[1] + radius * s])
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let u = (t0 + t * (t1 - t0)).clamp(t0, t1);
                nc.eval(u)
                    .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))
            }
            Self::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let (a, u_hat, v_hat) = ellipse_frame(*center, *major_end)?;
                let (s, c) = (t * TAU).sin_cos();
                Ok([
                    center[0] + a * c * u_hat[0] + minor_radius * s * v_hat[0],
                    center[1] + a * c * u_hat[1] + minor_radius * s * v_hat[1],
                ])
            }
            Self::Slot {
                center_a,
                center_b,
                radius,
            } => {
                let pieces = slot_boundary_segments(*center_a, *center_b, *radius)?;
                let (idx, local_t) = piecewise_arc_param(&pieces, t)?;
                pieces[idx].eval(local_t)
            }
            Self::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                let n = *sides as usize;
                if n < 3 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon requires sides >= 3, got {sides}"
                    )));
                }
                let t_wrapped = t.rem_euclid(1.0);
                let s = t_wrapped * (n as f64);
                let k = (s.floor() as usize).min(n - 1);
                let u = s - (k as f64);
                let p0 = polygon_vertex(*center, *radius, *sides, *rotation, k);
                let p1 = polygon_vertex(*center, *radius, *sides, *rotation, (k + 1) % n);
                Ok([p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1])])
            }
        }
    }

    /// Evaluates the unit tangent vector along this segment at normalized parameter `t` in `[0.0, 1.0]`.
    pub fn unit_tangent(&self, t: f64) -> Result<[f64; 2], SketchError> {
        if !t.is_finite() {
            return Err(SketchError::DegenerateGeometry(format!(
                "segment parameter must be finite, got {t}"
            )));
        }
        let d = match self {
            Self::Line { start, end } => [end[0] - start[0], end[1] - start[1]],
            Self::Arc {
                radius,
                start_angle,
                sweep,
                ..
            } => {
                let ang = start_angle + t * sweep;
                let (s, c) = ang.sin_cos();
                [-radius * sweep * s, radius * sweep * c]
            }
            Self::Circle { radius, .. } => {
                let ang = t * TAU;
                let (s, c) = ang.sin_cos();
                [-radius * TAU * s, radius * TAU * c]
            }
            Self::Nurbs(nc) => {
                let (t0, t1) = nc.domain();
                let u = (t0 + t * (t1 - t0)).clamp(t0, t1);
                let ders = nc
                    .eval_derivatives(u, 1)
                    .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                ders.get(1).copied().ok_or_else(|| {
                    SketchError::DegenerateGeometry("missing NURBS first derivative".to_string())
                })?
            }
            Self::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let (a, u_hat, v_hat) = ellipse_frame(*center, *major_end)?;
                let (s, c) = (t * TAU).sin_cos();
                [
                    (-a * TAU * s) * u_hat[0] + (minor_radius * TAU * c) * v_hat[0],
                    (-a * TAU * s) * u_hat[1] + (minor_radius * TAU * c) * v_hat[1],
                ]
            }
            Self::Slot {
                center_a,
                center_b,
                radius,
            } => {
                let pieces = slot_boundary_segments(*center_a, *center_b, *radius)?;
                let (idx, local_t) = piecewise_arc_param(&pieces, t)?;
                return pieces[idx].unit_tangent(local_t);
            }
            Self::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                let n = *sides as usize;
                if n < 3 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon requires sides >= 3, got {sides}"
                    )));
                }
                let t_wrapped = t.rem_euclid(1.0);
                let s = t_wrapped * (n as f64);
                let k = (s.floor() as usize).min(n - 1);
                let p0 = polygon_vertex(*center, *radius, *sides, *rotation, k);
                let p1 = polygon_vertex(*center, *radius, *sides, *rotation, (k + 1) % n);
                [p1[0] - p0[0], p1[1] - p0[1]]
            }
        };
        let len = d[0].hypot(d[1]);
        if !len.is_finite() || len <= DEGEN_LEN_TOL {
            return Err(SketchError::DegenerateGeometry(
                "segment tangent has zero norm".to_string(),
            ));
        }
        Ok([d[0] / len, d[1] / len])
    }

    /// Returns the start point of the segment (`t = 0.0`).
    #[inline]
    pub fn start_point(&self) -> Result<[f64; 2], SketchError> {
        self.eval(0.0)
    }

    /// Returns the end point of the segment (`t = 1.0`).
    #[inline]
    pub fn end_point(&self) -> Result<[f64; 2], SketchError> {
        self.eval(1.0)
    }

    /// Returns the midpoint of the segment (`t = 0.5`).
    #[inline]
    pub fn midpoint(&self) -> Result<[f64; 2], SketchError> {
        self.eval(0.5)
    }

    /// Returns the center point for `Arc`, `Circle`, `Ellipse`, `Slot`, and `Polygon` segments,
    /// or `None` otherwise.
    #[inline]
    pub const fn center_point(&self) -> Option<[f64; 2]> {
        match self {
            Self::Arc { center, .. }
            | Self::Circle { center, .. }
            | Self::Ellipse { center, .. }
            | Self::Polygon { center, .. } => Some(*center),
            Self::Slot {
                center_a, center_b, ..
            } => Some([
                0.5 * (center_a[0] + center_b[0]),
                0.5 * (center_a[1] + center_b[1]),
            ]),
            Self::Line { .. } | Self::Nurbs(_) => None,
        }
    }

    /// Computes total 2D arc length of this segment.
    pub fn length(&self) -> Result<f64, SketchError> {
        match self {
            Self::Line { start, end } => Ok(dist2(*start, *end)),
            Self::Arc { radius, sweep, .. } => Ok(radius * sweep.abs()),
            Self::Circle { radius, .. } => Ok(TAU * radius),
            Self::Nurbs(nc) => {
                let seg = cadr::brep::ProfileSegment2d::Nurbs(nc.clone());
                Ok(seg.length()?)
            }
            Self::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let nc = ellipse_to_nurbs(*center, *major_end, *minor_radius)?;
                let seg = cadr::brep::ProfileSegment2d::Nurbs(nc);
                Ok(seg.length()?)
            }
            Self::Slot {
                center_a,
                center_b,
                radius,
            } => Ok(2.0 * dist2(*center_a, *center_b) + TAU * radius),
            Self::Polygon { radius, sides, .. } => {
                if *sides < 3 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon requires sides >= 3, got {sides}"
                    )));
                }
                Ok((*sides as f64) * 2.0 * radius * (PI / (*sides as f64)).sin())
            }
        }
    }

    /// Discretizes this segment into an ordered 2D polyline `(points, closed)` for viewport rendering.
    pub fn sample_polyline(
        &self,
        min_curve_steps: usize,
    ) -> Result<(Vec<[f64; 2]>, bool), SketchError> {
        let curve_steps = min_curve_steps.max(8);
        match self {
            Self::Line { start, end } => Ok((vec![*start, *end], false)),
            Self::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let n = ((sweep.abs() / (PI / 16.0)).ceil() as usize).clamp(8, 64);
                let mut pts = Vec::with_capacity(n + 1);
                for k in 0..=n {
                    let ang = start_angle + sweep * (k as f64) / (n as f64);
                    let (s, c) = ang.sin_cos();
                    pts.push([center[0] + radius * c, center[1] + radius * s]);
                }
                Ok((pts, false))
            }
            Self::Circle { center, radius } => {
                let n = curve_steps.max(32);
                let mut pts = Vec::with_capacity(n);
                for k in 0..n {
                    let ang = TAU * (k as f64) / (n as f64);
                    let (s, c) = ang.sin_cos();
                    pts.push([center[0] + radius * c, center[1] + radius * s]);
                }
                Ok((pts, true))
            }
            Self::Nurbs(nc) => {
                let n = curve_steps.max(32);
                let (t0, t1) = nc.domain();
                let mut pts = Vec::with_capacity(n + 1);
                for k in 0..=n {
                    let t = (t0 + (t1 - t0) * (k as f64) / (n as f64)).clamp(t0, t1);
                    pts.push(
                        nc.eval(t)
                            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?,
                    );
                }
                Ok((pts, false))
            }
            Self::Ellipse {
                center,
                major_end,
                minor_radius,
            } => {
                let n = curve_steps.max(48);
                let (a, u_hat, v_hat) = ellipse_frame(*center, *major_end)?;
                let mut pts = Vec::with_capacity(n);
                for k in 0..n {
                    let (s, c) = (TAU * (k as f64) / (n as f64)).sin_cos();
                    pts.push([
                        center[0] + a * c * u_hat[0] + minor_radius * s * v_hat[0],
                        center[1] + a * c * u_hat[1] + minor_radius * s * v_hat[1],
                    ]);
                }
                Ok((pts, true))
            }
            Self::Slot {
                center_a,
                center_b,
                radius,
            } => {
                let pieces = slot_boundary_segments(*center_a, *center_b, *radius)?;
                let arc_steps = (curve_steps / 2).clamp(12, 32);
                let mut pts = Vec::with_capacity(2 + 2 * arc_steps);
                for piece in &pieces {
                    match piece {
                        Self::Line { start, .. } => pts.push(*start),
                        Self::Arc {
                            center,
                            radius,
                            start_angle,
                            sweep,
                        } => {
                            for k in 0..arc_steps {
                                let ang = start_angle + sweep * (k as f64) / (arc_steps as f64);
                                let (s, c) = ang.sin_cos();
                                pts.push([center[0] + radius * c, center[1] + radius * s]);
                            }
                        }
                        _ => {}
                    }
                }
                Ok((pts, true))
            }
            Self::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                if *sides < 3 {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "polygon requires sides >= 3, got {sides}"
                    )));
                }
                let n = *sides as usize;
                let mut pts = Vec::with_capacity(n);
                for k in 0..n {
                    pts.push(polygon_vertex(*center, *radius, *sides, *rotation, k));
                }
                Ok((pts, true))
            }
        }
    }
}

fn ellipse_frame(
    center: [f64; 2],
    major_end: [f64; 2],
) -> Result<(f64, [f64; 2], [f64; 2]), SketchError> {
    let dx = major_end[0] - center[0];
    let dy = major_end[1] - center[1];
    let a = dx.hypot(dy);
    if !a.is_finite() || a <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(format!(
            "ellipse semi-major axis is degenerate: {a}"
        )));
    }
    let u_hat = [dx / a, dy / a];
    let v_hat = [-u_hat[1], u_hat[0]];
    Ok((a, u_hat, v_hat))
}

#[inline]
fn polygon_vertex(center: [f64; 2], radius: f64, sides: u32, rotation: f64, k: usize) -> [f64; 2] {
    let ang = rotation + (k as f64) * TAU / (sides as f64);
    let (s, c) = ang.sin_cos();
    [center[0] + radius * c, center[1] + radius * s]
}

fn piecewise_arc_param(
    pieces: &[SketchSegmentKind; 4],
    t: f64,
) -> Result<(usize, f64), SketchError> {
    let mut lengths = [0.0_f64; 4];
    let mut total = 0.0_f64;
    for (i, seg) in pieces.iter().enumerate() {
        let len = seg.length()?;
        lengths[i] = len;
        total += len;
    }
    if total <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(
            "slot boundary has zero total length".to_string(),
        ));
    }
    let mut target = t.rem_euclid(1.0) * total;
    for (i, &len) in lengths.iter().enumerate() {
        if target <= len || i == 3 {
            let local = if len > DEGEN_LEN_TOL {
                (target / len).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Ok((i, local));
        }
        target -= len;
    }
    Ok((3, 1.0))
}

/// Converts a validated ellipse into an exact closed CCW 9-control-point rational quadratic NURBS.
pub(crate) fn ellipse_to_nurbs(
    center: [f64; 2],
    major_end: [f64; 2],
    minor_radius: f64,
) -> Result<NurbsCurve2d, SketchError> {
    if !minor_radius.is_finite() || minor_radius <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(format!(
            "ellipse minor_radius must be finite and positive, got {minor_radius}"
        )));
    }
    let (a, u_hat, v_hat) = ellipse_frame(center, major_end)?;
    let b = minor_radius;
    let w = FRAC_1_SQRT_2;
    let local_pts: [([f64; 2], f64); 9] = [
        ([a, 0.0], 1.0),
        ([a, b], w),
        ([0.0, b], 1.0),
        ([-a, b], w),
        ([-a, 0.0], 1.0),
        ([-a, -b], w),
        ([0.0, -b], 1.0),
        ([a, -b], w),
        ([a, 0.0], 1.0),
    ];
    let mut ctrl_pts = Vec::with_capacity(9);
    for ([lx, ly], wt) in local_pts {
        let px = center[0] + lx * u_hat[0] + ly * v_hat[0];
        let py = center[1] + lx * u_hat[1] + ly * v_hat[1];
        ctrl_pts.push([px * wt, py * wt, wt]);
    }
    let knots = vec![
        0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
    ];
    NurbsCurve2d::new(2, knots, ctrl_pts)
        .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))
}

/// Expands a straight obround slot into its 4 exact CCW boundary segments (2 lines + 2 semicircles).
pub(crate) fn slot_boundary_segments(
    center_a: [f64; 2],
    center_b: [f64; 2],
    radius: f64,
) -> Result<[SketchSegmentKind; 4], SketchError> {
    let dx = center_b[0] - center_a[0];
    let dy = center_b[1] - center_a[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(format!(
            "slot center spacing is degenerate: {len}"
        )));
    }
    if !radius.is_finite() || radius <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(format!(
            "slot radius must be finite and positive, got {radius}"
        )));
    }
    let ux = dx / len;
    let uy = dy / len;
    // Right-hand outward normal and left-hand outward normal along A -> B.
    let nr = [uy, -ux];
    let nl = [-uy, ux];
    let theta = uy.atan2(ux);

    let a_right = [center_a[0] + radius * nr[0], center_a[1] + radius * nr[1]];
    let b_right = [center_b[0] + radius * nr[0], center_b[1] + radius * nr[1]];
    let b_left = [center_b[0] + radius * nl[0], center_b[1] + radius * nl[1]];
    let a_left = [center_a[0] + radius * nl[0], center_a[1] + radius * nl[1]];

    Ok([
        SketchSegmentKind::Line {
            start: a_right,
            end: b_right,
        },
        SketchSegmentKind::Arc {
            center: center_b,
            radius,
            start_angle: theta - FRAC_PI_2,
            sweep: PI,
        },
        SketchSegmentKind::Line {
            start: b_left,
            end: a_left,
        },
        SketchSegmentKind::Arc {
            center: center_a,
            radius,
            start_angle: theta + FRAC_PI_2,
            sweep: PI,
        },
    ])
}

/// Expands a regular N-gon into its `sides` exact CCW line segments.
pub(crate) fn polygon_boundary_segments(
    center: [f64; 2],
    radius: f64,
    sides: u32,
    rotation: f64,
) -> Result<Vec<SketchSegmentKind>, SketchError> {
    let kind = SketchSegmentKind::Polygon {
        center,
        radius,
        sides,
        rotation,
    };
    kind.validate()?;
    let n = sides as usize;
    let mut segs = Vec::with_capacity(n);
    for k in 0..n {
        let p0 = polygon_vertex(center, radius, sides, rotation, k);
        let p1 = polygon_vertex(center, radius, sides, rotation, (k + 1) % n);
        segs.push(SketchSegmentKind::Line { start: p0, end: p1 });
    }
    Ok(segs)
}

/// 2D curve or line segment entity inside a [`Sketch2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchSegment2 {
    /// Unique segment identifier.
    pub id: SketchSegmentId,
    /// Underlying geometric representation.
    pub kind: SketchSegmentKind,
    /// When `true`, segment geometry remains constant during constraint solving.
    pub fixed: bool,
    /// When `true`, segment serves as reference/construction geometry and is excluded from profiles.
    pub is_construction: bool,
}

/// Solver evaluation mode governing interactive edits.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum RecomputeMode {
    /// Re-solves constraints immediately on edit notifications (`solve_if_immediate`).
    #[default]
    Immediate,
    /// Defers solving during interactive edits until `solve_sketch` or `commit_exit` is called.
    DeferredOnExit,
}

/// Canonical 2D parametric sketch container storing entities, constraints, and associative projections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sketch2d {
    /// Supporting 3D plane for this sketch.
    pub plane: SketchPlane,
    /// Point entities keyed deterministically by [`SketchPointId`].
    pub points: BTreeMap<SketchPointId, SketchPoint2>,
    /// Curve/line segments keyed deterministically by [`SketchSegmentId`].
    pub segments: BTreeMap<SketchSegmentId, SketchSegment2>,
    /// Constraint entries keyed deterministically by [`SketchConstraintId`].
    pub constraints: BTreeMap<SketchConstraintId, SketchConstraintEntry>,
    /// Associative B-Rep edge projections keyed by target [`SketchSegmentId`].
    pub projected_edges: BTreeMap<SketchSegmentId, ProjectedEdgeRef>,
    /// Recompute policy applied by [`crate::solver::solve_if_immediate`].
    pub recompute_mode: RecomputeMode,
    dirty: bool,
    next_point_id: u32,
    next_segment_id: u32,
    next_constraint_id: u32,
}

impl Sketch2d {
    /// Creates an empty [`Sketch2d`] lying on `plane`.
    #[inline]
    pub const fn new(plane: SketchPlane) -> Self {
        Self {
            plane,
            points: BTreeMap::new(),
            segments: BTreeMap::new(),
            constraints: BTreeMap::new(),
            projected_edges: BTreeMap::new(),
            recompute_mode: RecomputeMode::Immediate,
            dirty: false,
            next_point_id: 0,
            next_segment_id: 0,
            next_constraint_id: 0,
        }
    }

    /// Creates an empty [`Sketch2d`] lying on the global XY plane.
    #[inline]
    pub const fn xy() -> Self {
        Self::new(SketchPlane::xy())
    }

    /// Adds a 2D point entity and returns its monotonic [`SketchPointId`].
    pub fn add_point(
        &mut self,
        xy: [f64; 2],
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchPointId, SketchError> {
        check_finite2(xy, "sketch point")?;
        let id = SketchPointId(self.next_point_id);
        self.next_point_id = self
            .next_point_id
            .checked_add(1)
            .ok_or_else(|| SketchError::InvalidOperation("point ID overflow".to_string()))?;
        self.points.insert(
            id,
            SketchPoint2 {
                id,
                xy,
                fixed,
                is_construction,
            },
        );
        self.dirty = true;
        Ok(id)
    }

    /// Adds a validated 2D segment entity and returns its monotonic [`SketchSegmentId`].
    pub fn add_segment(
        &mut self,
        kind: SketchSegmentKind,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        kind.validate()?;
        let id = SketchSegmentId(self.next_segment_id);
        self.next_segment_id = self
            .next_segment_id
            .checked_add(1)
            .ok_or_else(|| SketchError::InvalidOperation("segment ID overflow".to_string()))?;
        self.segments.insert(
            id,
            SketchSegment2 {
                id,
                kind,
                fixed,
                is_construction,
            },
        );
        self.dirty = true;
        Ok(id)
    }

    /// Adds a 2D line segment between `start` and `end`.
    #[inline]
    pub fn add_line(
        &mut self,
        start: [f64; 2],
        end: [f64; 2],
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Line { start, end },
            fixed,
            is_construction,
        )
    }

    /// Adds a 2D circular arc segment.
    #[inline]
    pub fn add_arc(
        &mut self,
        center: [f64; 2],
        radius: f64,
        start_angle: f64,
        sweep: f64,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
            fixed,
            is_construction,
        )
    }

    /// Adds a 2D full circle segment.
    #[inline]
    pub fn add_circle(
        &mut self,
        center: [f64; 2],
        radius: f64,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Circle { center, radius },
            fixed,
            is_construction,
        )
    }

    /// Adds a 2D rational B-spline (NURBS) segment.
    #[inline]
    pub fn add_nurbs(
        &mut self,
        curve: NurbsCurve2d,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(SketchSegmentKind::Nurbs(curve), fixed, is_construction)
    }

    /// Adds a 2D full closed ellipse segment.
    #[inline]
    pub fn add_ellipse(
        &mut self,
        center: [f64; 2],
        major_end: [f64; 2],
        minor_radius: f64,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Ellipse {
                center,
                major_end,
                minor_radius,
            },
            fixed,
            is_construction,
        )
    }

    /// Adds a 2D straight obround slot segment with exact semicircular ends.
    #[inline]
    pub fn add_slot(
        &mut self,
        center_a: [f64; 2],
        center_b: [f64; 2],
        radius: f64,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Slot {
                center_a,
                center_b,
                radius,
            },
            fixed,
            is_construction,
        )
    }

    /// Adds a 2D regular N-gon (`sides >= 3`) segment.
    #[inline]
    pub fn add_polygon(
        &mut self,
        center: [f64; 2],
        radius: f64,
        sides: u32,
        rotation: f64,
        fixed: bool,
        is_construction: bool,
    ) -> Result<SketchSegmentId, SketchError> {
        self.add_segment(
            SketchSegmentKind::Polygon {
                center,
                radius,
                sides,
                rotation,
            },
            fixed,
            is_construction,
        )
    }

    /// Validates and adds a constraint, returning its monotonic [`SketchConstraintId`].
    #[inline]
    pub fn add_constraint(
        &mut self,
        constraint: SketchConstraint,
    ) -> Result<SketchConstraintId, SketchError> {
        self.add_constraint_with_meta(constraint, false, None)
    }

    /// Validates and adds a constraint with explicit `driven` mode and optional `expr` text.
    pub fn add_constraint_with_meta(
        &mut self,
        constraint: SketchConstraint,
        driven: bool,
        expr: Option<String>,
    ) -> Result<SketchConstraintId, SketchError> {
        validate_constraint(self, &constraint)?;
        let id = SketchConstraintId(self.next_constraint_id);
        self.next_constraint_id = self
            .next_constraint_id
            .checked_add(1)
            .ok_or_else(|| SketchError::InvalidOperation("constraint ID overflow".to_string()))?;
        self.constraints.insert(
            id,
            SketchConstraintEntry {
                id,
                constraint,
                enabled: true,
                driven,
                expr,
            },
        );
        self.dirty = true;
        Ok(id)
    }

    /// Removes a point and any constraints referencing it.
    pub fn remove_point(&mut self, id: SketchPointId) -> Result<SketchPoint2, SketchError> {
        let removed = self
            .points
            .remove(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        let target = SketchEntityRef::Point(id);
        self.constraints
            .retain(|_, entry| !entry.constraint.references_entity(target));
        self.dirty = true;
        Ok(removed)
    }

    /// Removes a segment along with its projection record and referencing constraints.
    pub fn remove_segment(&mut self, id: SketchSegmentId) -> Result<SketchSegment2, SketchError> {
        let removed = self
            .segments
            .remove(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        self.projected_edges.remove(&id);
        let target = SketchEntityRef::Segment(id);
        self.constraints
            .retain(|_, entry| !entry.constraint.references_entity(target));
        self.dirty = true;
        Ok(removed)
    }

    /// Removes a constraint by identifier.
    pub fn remove_constraint(
        &mut self,
        id: SketchConstraintId,
    ) -> Result<SketchConstraintEntry, SketchError> {
        let removed = self
            .constraints
            .remove(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        self.dirty = true;
        Ok(removed)
    }

    /// Returns a shared reference to the point identified by `id`.
    pub fn get_point(&self, id: SketchPointId) -> Result<&SketchPoint2, SketchError> {
        self.points
            .get(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Returns a mutable reference to the point identified by `id` and marks the sketch dirty.
    pub fn get_point_mut(&mut self, id: SketchPointId) -> Result<&mut SketchPoint2, SketchError> {
        self.dirty = true;
        self.points
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Updates point coordinates and marks the sketch dirty.
    pub fn set_point_xy(&mut self, id: SketchPointId, xy: [f64; 2]) -> Result<(), SketchError> {
        check_finite2(xy, "sketch point")?;
        let pt = self
            .points
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        pt.xy = xy;
        self.dirty = true;
        Ok(())
    }

    /// Sets the `fixed` flag on a point and marks the sketch dirty.
    pub fn set_point_fixed(&mut self, id: SketchPointId, fixed: bool) -> Result<(), SketchError> {
        let pt = self
            .points
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        pt.fixed = fixed;
        self.dirty = true;
        Ok(())
    }

    /// Returns a shared reference to the segment identified by `id`.
    pub fn get_segment(&self, id: SketchSegmentId) -> Result<&SketchSegment2, SketchError> {
        self.segments
            .get(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Returns a mutable reference to the segment identified by `id` and marks the sketch dirty.
    pub fn get_segment_mut(
        &mut self,
        id: SketchSegmentId,
    ) -> Result<&mut SketchSegment2, SketchError> {
        self.dirty = true;
        self.segments
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Replaces the geometry of an existing segment after validation and marks the sketch dirty.
    pub fn set_segment_kind(
        &mut self,
        id: SketchSegmentId,
        kind: SketchSegmentKind,
    ) -> Result<(), SketchError> {
        kind.validate()?;
        let seg = self
            .segments
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        seg.kind = kind;
        self.dirty = true;
        Ok(())
    }

    /// Sets the `fixed` flag on a segment and marks the sketch dirty.
    pub fn set_segment_fixed(
        &mut self,
        id: SketchSegmentId,
        fixed: bool,
    ) -> Result<(), SketchError> {
        let seg = self
            .segments
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        seg.fixed = fixed;
        self.dirty = true;
        Ok(())
    }

    /// Sets the `is_construction` flag on a segment and marks the sketch dirty.
    pub fn set_segment_construction(
        &mut self,
        id: SketchSegmentId,
        is_construction: bool,
    ) -> Result<(), SketchError> {
        let seg = self
            .segments
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        seg.is_construction = is_construction;
        self.dirty = true;
        Ok(())
    }

    /// Returns a shared reference to a constraint entry.
    pub fn get_constraint(
        &self,
        id: SketchConstraintId,
    ) -> Result<&SketchConstraintEntry, SketchError> {
        self.constraints
            .get(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))
    }

    /// Enables or disables a constraint and marks the sketch dirty.
    pub fn set_constraint_enabled(
        &mut self,
        id: SketchConstraintId,
        enabled: bool,
    ) -> Result<(), SketchError> {
        let entry = self
            .constraints
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        entry.enabled = enabled;
        self.dirty = true;
        Ok(())
    }

    /// Toggles whether a constraint is `driven` (reference readout) vs driving, and updates its
    /// measured value when switched to driven.
    pub fn set_constraint_driven(
        &mut self,
        id: SketchConstraintId,
        driven: bool,
    ) -> Result<(), SketchError> {
        if driven {
            let measured = {
                let entry = self.get_constraint(id)?;
                self.measure_constraint_value(&entry.constraint)?
            };
            if let Some(val) = measured {
                self.set_constraint_value(id, val)?;
            }
        }
        let entry = self
            .constraints
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        entry.driven = driven;
        self.dirty = true;
        Ok(())
    }

    /// Updates the optional parametric expression metadata stored on a constraint entry.
    pub fn set_constraint_expr(
        &mut self,
        id: SketchConstraintId,
        expr: Option<String>,
    ) -> Result<(), SketchError> {
        let entry = self
            .constraints
            .get_mut(&id)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{id}")))?;
        entry.expr = expr;
        self.dirty = true;
        Ok(())
    }

    /// Updates the numeric value payload of a dimensional constraint and validates it.
    pub fn set_constraint_value(
        &mut self,
        id: SketchConstraintId,
        value: f64,
    ) -> Result<(), SketchError> {
        let updated = {
            let entry = self.get_constraint(id)?;
            match entry.constraint {
                SketchConstraint::Distance(a, b, _) => SketchConstraint::Distance(a, b, value),
                SketchConstraint::HorizontalDistance(a, b, _) => {
                    SketchConstraint::HorizontalDistance(a, b, value)
                }
                SketchConstraint::VerticalDistance(a, b, _) => {
                    SketchConstraint::VerticalDistance(a, b, value)
                }
                SketchConstraint::Radius(s, _) => SketchConstraint::Radius(s, value),
                SketchConstraint::Diameter(s, _) => SketchConstraint::Diameter(s, value),
                SketchConstraint::Angle(a, b, _) => SketchConstraint::Angle(a, b, value),
                _ => {
                    return Err(SketchError::InvalidOperation(format!(
                        "constraint {id} has no numeric dimension value"
                    )));
                }
            }
        };
        validate_constraint(self, &updated)?;
        if let Some(entry) = self.constraints.get_mut(&id) {
            entry.constraint = updated;
        }
        self.dirty = true;
        Ok(())
    }

    /// Measures the current geometric scalar value for a dimensional constraint, or returns `None`
    /// for geometric constraints without a scalar dimension.
    pub fn measure_constraint_value(
        &self,
        constraint: &SketchConstraint,
    ) -> Result<Option<f64>, SketchError> {
        let val = match *constraint {
            SketchConstraint::Distance(a, b, _) => {
                let pa = self.resolve_point_handle(a)?;
                let pb = self.resolve_point_handle(b)?;
                Some(dist2(pa, pb))
            }
            SketchConstraint::HorizontalDistance(a, b, _) => {
                let pa = self.resolve_point_handle(a)?;
                let pb = self.resolve_point_handle(b)?;
                Some((pb[0] - pa[0]).abs())
            }
            SketchConstraint::VerticalDistance(a, b, _) => {
                let pa = self.resolve_point_handle(a)?;
                let pb = self.resolve_point_handle(b)?;
                Some((pb[1] - pa[1]).abs())
            }
            SketchConstraint::Radius(sid, _) | SketchConstraint::Diameter(sid, _) => {
                let r = match self.get_segment(sid)?.kind {
                    SketchSegmentKind::Circle { radius, .. }
                    | SketchSegmentKind::Arc { radius, .. }
                    | SketchSegmentKind::Slot { radius, .. }
                    | SketchSegmentKind::Polygon { radius, .. } => radius,
                    _ => {
                        return Err(SketchError::InvalidOperation(format!(
                            "segment {sid} has no radius"
                        )));
                    }
                };
                Some(if matches!(constraint, SketchConstraint::Diameter(..)) {
                    2.0 * r
                } else {
                    r
                })
            }
            SketchConstraint::Angle(sa, sb, _) => {
                let (
                    SketchSegmentKind::Line { start: a0, end: a1 },
                    SketchSegmentKind::Line { start: b0, end: b1 },
                ) = (&self.get_segment(sa)?.kind, &self.get_segment(sb)?.kind)
                else {
                    return Err(SketchError::InvalidOperation(
                        "angle measurement requires two line segments".to_string(),
                    ));
                };
                let d1 = [a1[0] - a0[0], a1[1] - a0[1]];
                let d2 = [b1[0] - b0[0], b1[1] - b0[1]];
                let cross = d1[0] * d2[1] - d1[1] * d2[0];
                let dot = d1[0] * d2[0] + d1[1] * d2[1];
                Some(cross.atan2(dot))
            }
            _ => None,
        };
        Ok(val)
    }

    /// Recomputes measured values for all enabled `driven` constraints from current geometry.
    pub fn update_driven_constraint_values(&mut self) -> Result<(), SketchError> {
        let ids: Vec<SketchConstraintId> = self
            .constraints
            .iter()
            .filter_map(|(&id, e)| (e.enabled && e.driven).then_some(id))
            .collect();
        for id in ids {
            let measured = {
                let entry = self.get_constraint(id)?;
                self.measure_constraint_value(&entry.constraint)?
            };
            if let Some(val) = measured
                && let Some(entry) = self.constraints.get_mut(&id)
            {
                match &mut entry.constraint {
                    SketchConstraint::Distance(_, _, v)
                    | SketchConstraint::HorizontalDistance(_, _, v)
                    | SketchConstraint::VerticalDistance(_, _, v)
                    | SketchConstraint::Radius(_, v)
                    | SketchConstraint::Diameter(_, v)
                    | SketchConstraint::Angle(_, _, v) => *v = val,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Evaluates the current 2D position `[u, v]` referenced by `handle`.
    pub fn resolve_point_handle(&self, handle: PointHandle) -> Result<[f64; 2], SketchError> {
        match handle {
            PointHandle::Point(id) => Ok(self.get_point(id)?.xy),
            PointHandle::SegmentStart(id) => self.get_segment(id)?.kind.start_point(),
            PointHandle::SegmentEnd(id) => self.get_segment(id)?.kind.end_point(),
            PointHandle::SegmentCenter(id) => {
                let seg = self.get_segment(id)?;
                seg.kind.center_point().ok_or_else(|| {
                    SketchError::InvalidOperation(format!("{id} does not have a center point"))
                })
            }
        }
    }

    /// Updates the solver recomputation policy.
    #[inline]
    pub fn set_recompute_mode(&mut self, mode: RecomputeMode) {
        self.recompute_mode = mode;
    }

    /// Returns the active solver recomputation policy.
    #[inline]
    pub const fn recompute_mode(&self) -> RecomputeMode {
        self.recompute_mode
    }

    /// Returns `true` when geometry or constraints changed since the last solve.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Marks the sketch as requiring a constraint solve.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Clears the dirty flag after solving.
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }
}

impl Default for Sketch2d {
    fn default() -> Self {
        Self::xy()
    }
}
