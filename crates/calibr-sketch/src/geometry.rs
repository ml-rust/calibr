//! 2D sketch plane, point/segment geometry primitives, and canonical `Sketch2d` container.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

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

    /// Returns the center point for `Arc` and `Circle` segments, or `None` otherwise.
    #[inline]
    pub const fn center_point(&self) -> Option<[f64; 2]> {
        match self {
            Self::Arc { center, .. } | Self::Circle { center, .. } => Some(*center),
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
        }
    }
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

    /// Validates and adds a constraint, returning its monotonic [`SketchConstraintId`].
    pub fn add_constraint(
        &mut self,
        constraint: SketchConstraint,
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
