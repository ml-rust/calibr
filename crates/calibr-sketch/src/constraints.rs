//! 2D sketch constraints, deterministic equation-variable compiler, and analytic Jacobians.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use cadr::nurbs::{NurbsCurve2d, ders_basis_funs, find_span};
use serde::{Deserialize, Serialize};

use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, Sketch2d, SketchSegmentKind, dist2};
use crate::ids::{
    PointHandle, SketchConstraintId, SketchEntityRef, SketchPointId, SketchSegmentId,
};

/// Geometric or dimensional constraint applied within a [`Sketch2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SketchConstraint {
    /// Pins every free scalar parameter of `SketchEntityRef` at its snapshot value.
    Fixed(SketchEntityRef),
    /// Forces two 2D point handles to coincide (`2` scalar equations).
    Coincident(PointHandle, PointHandle),
    /// Constrains Euclidean distance between two point handles (`1` scalar equation).
    Distance(PointHandle, PointHandle, f64),
    /// Constrains horizontal distance (`|x_a - x_b|`) between two point handles (`1` scalar equation).
    HorizontalDistance(PointHandle, PointHandle, f64),
    /// Constrains vertical distance (`|y_a - y_b|`) between two point handles (`1` scalar equation).
    VerticalDistance(PointHandle, PointHandle, f64),
    /// Constrains a segment to lie horizontally (`dy = 0`).
    Horizontal(SketchSegmentId),
    /// Constrains a segment to lie vertically (`dx = 0`).
    Vertical(SketchSegmentId),
    /// Constrains two line segments to have parallel directions (`d1 x d2 = 0`).
    Parallel(SketchSegmentId, SketchSegmentId),
    /// Constrains two line segments to be orthogonal (`d1 . d2 = 0`).
    Perpendicular(SketchSegmentId, SketchSegmentId),
    /// Constrains the signed angle in radians from the first line to the second.
    Angle(SketchSegmentId, SketchSegmentId, f64),
    /// Constrains a point handle to lie on the infinite line through a line segment.
    PointOnLine(PointHandle, SketchSegmentId),
    /// Constrains a point handle to lie on a circle or arc's supporting circle.
    PointOnCircle(PointHandle, SketchSegmentId),
    /// Constrains two segments (line, arc, circle, or NURBS) to be tangent.
    Tangent(SketchSegmentId, SketchSegmentId),
    /// Constrains two segments (line, arc, circle, or NURBS) to have equal arc length.
    EqualLength(SketchSegmentId, SketchSegmentId),
    /// Constrains two circles or arcs to have equal radius.
    EqualRadius(SketchSegmentId, SketchSegmentId),
    /// Constrains two circles or arcs to share the same center (`2` scalar equations).
    Concentric(SketchSegmentId, SketchSegmentId),
    /// Constrains a point handle to lie at the midpoint of a line or arc (`2` scalar equations).
    Midpoint(PointHandle, SketchSegmentId),
    /// Constrains two point handles to be symmetric across a line segment (`2` scalar equations).
    Symmetric(PointHandle, PointHandle, SketchSegmentId),
    /// Constrains the radius of an arc, circle, slot, or polygon to `f64`.
    Radius(SketchSegmentId, f64),
    /// Constrains the diameter (`2 * radius`) of an arc, circle, slot, or polygon to `f64`.
    Diameter(SketchSegmentId, f64),
}

impl SketchConstraint {
    /// Returns `true` when this constraint directly references `entity`.
    pub fn references_entity(&self, entity: SketchEntityRef) -> bool {
        let matches_handle = |h: PointHandle| h.entity_ref() == entity;
        let matches_seg = |s: SketchSegmentId| entity == SketchEntityRef::Segment(s);
        match *self {
            Self::Fixed(e) => e == entity,
            Self::Coincident(a, b)
            | Self::Distance(a, b, _)
            | Self::HorizontalDistance(a, b, _)
            | Self::VerticalDistance(a, b, _) => matches_handle(a) || matches_handle(b),
            Self::Horizontal(s) | Self::Vertical(s) | Self::Radius(s, _) | Self::Diameter(s, _) => {
                matches_seg(s)
            }
            Self::Parallel(a, b)
            | Self::Perpendicular(a, b)
            | Self::Angle(a, b, _)
            | Self::Tangent(a, b)
            | Self::EqualLength(a, b)
            | Self::EqualRadius(a, b)
            | Self::Concentric(a, b) => matches_seg(a) || matches_seg(b),
            Self::PointOnLine(h, s) | Self::PointOnCircle(h, s) | Self::Midpoint(h, s) => {
                matches_handle(h) || matches_seg(s)
            }
            Self::Symmetric(a, b, s) => matches_handle(a) || matches_handle(b) || matches_seg(s),
        }
    }
}

/// Stored constraint entry paired with its identifier, active toggle, and optional driving/expr metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchConstraintEntry {
    /// Unique constraint identifier.
    pub id: SketchConstraintId,
    /// Constraint definition.
    pub constraint: SketchConstraint,
    /// When `false`, the constraint is excluded from compilation and diagnostics.
    pub enabled: bool,
    /// When `true`, the constraint is a reference (driven) readout skipped during solving.
    #[serde(default)]
    pub driven: bool,
    /// Optional parametric expression driving this constraint's numeric value (e.g. `"width * 0.5"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
}

/// Validates that all entity handles and numeric parameters in `constraint` are valid in `sketch`.
pub fn validate_constraint(
    sketch: &Sketch2d,
    constraint: &SketchConstraint,
) -> Result<(), SketchError> {
    let check_entity = |e: SketchEntityRef| -> Result<(), SketchError> {
        match e {
            SketchEntityRef::Point(id) => {
                sketch.get_point(id)?;
                Ok(())
            }
            SketchEntityRef::Segment(id) => {
                sketch.get_segment(id)?;
                Ok(())
            }
        }
    };
    let check_handle = |h: PointHandle| -> Result<(), SketchError> {
        if let PointHandle::SegmentStart(sid) | PointHandle::SegmentEnd(sid) = h
            && matches!(
                sketch.get_segment(sid)?.kind,
                SketchSegmentKind::Slot { .. }
            )
        {
            return Err(SketchError::InvalidOperation(format!(
                "closed slot segment {sid} has no distinct endpoint handle; reference center instead"
            )));
        }
        let _ = sketch.resolve_point_handle(h)?;
        Ok(())
    };
    let check_line = |id: SketchSegmentId| -> Result<(), SketchError> {
        let seg = sketch.get_segment(id)?;
        match seg.kind {
            SketchSegmentKind::Line { .. } => Ok(()),
            _ => Err(SketchError::InvalidOperation(format!(
                "constraint requires a line segment, got {id}"
            ))),
        }
    };
    let check_orientation_seg = |id: SketchSegmentId| -> Result<(), SketchError> {
        let seg = sketch.get_segment(id)?;
        match seg.kind {
            SketchSegmentKind::Line { .. }
            | SketchSegmentKind::Arc { .. }
            | SketchSegmentKind::Slot { .. }
            | SketchSegmentKind::Ellipse { .. } => Ok(()),
            _ => Err(SketchError::InvalidOperation(format!(
                "constraint requires a line, arc, slot, or ellipse segment, got {id}"
            ))),
        }
    };
    let check_line_or_arc = |id: SketchSegmentId| -> Result<(), SketchError> {
        let seg = sketch.get_segment(id)?;
        match seg.kind {
            SketchSegmentKind::Line { .. } | SketchSegmentKind::Arc { .. } => Ok(()),
            _ => Err(SketchError::InvalidOperation(format!(
                "constraint requires a line or arc segment, got {id}"
            ))),
        }
    };
    let check_circle_or_arc = |id: SketchSegmentId| -> Result<(), SketchError> {
        let seg = sketch.get_segment(id)?;
        match seg.kind {
            SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. } => Ok(()),
            _ => Err(SketchError::InvalidOperation(format!(
                "constraint requires a circle or arc segment, got {id}"
            ))),
        }
    };
    let check_radius_seg = |id: SketchSegmentId| -> Result<(), SketchError> {
        let seg = sketch.get_segment(id)?;
        match seg.kind {
            SketchSegmentKind::Circle { .. }
            | SketchSegmentKind::Arc { .. }
            | SketchSegmentKind::Slot { .. }
            | SketchSegmentKind::Polygon { .. } => Ok(()),
            _ => Err(SketchError::InvalidOperation(format!(
                "radius/diameter constraint requires a circle, arc, slot, or polygon segment, got {id}"
            ))),
        }
    };

    match *constraint {
        SketchConstraint::Fixed(e) => check_entity(e),
        SketchConstraint::Coincident(a, b) => {
            check_handle(a)?;
            check_handle(b)
        }
        SketchConstraint::Distance(a, b, d)
        | SketchConstraint::HorizontalDistance(a, b, d)
        | SketchConstraint::VerticalDistance(a, b, d) => {
            check_handle(a)?;
            check_handle(b)?;
            if !d.is_finite() || d < 0.0 {
                return Err(SketchError::InvalidOperation(format!(
                    "distance must be finite and non-negative, got {d}"
                )));
            }
            Ok(())
        }
        SketchConstraint::Horizontal(s) | SketchConstraint::Vertical(s) => check_orientation_seg(s),
        SketchConstraint::Parallel(a, b) | SketchConstraint::Perpendicular(a, b) => {
            check_line(a)?;
            check_line(b)
        }
        SketchConstraint::Angle(a, b, theta) => {
            check_line(a)?;
            check_line(b)?;
            if !theta.is_finite() {
                return Err(SketchError::InvalidOperation(format!(
                    "angle must be finite, got {theta}"
                )));
            }
            Ok(())
        }
        SketchConstraint::PointOnLine(h, s) => {
            check_handle(h)?;
            check_line(s)
        }
        SketchConstraint::PointOnCircle(h, s) => {
            check_handle(h)?;
            check_circle_or_arc(s)
        }
        SketchConstraint::Tangent(a, b) => {
            let sa = &sketch.get_segment(a)?.kind;
            let sb = &sketch.get_segment(b)?.kind;
            let supported = |k: &SketchSegmentKind| {
                matches!(
                    k,
                    SketchSegmentKind::Line { .. }
                        | SketchSegmentKind::Arc { .. }
                        | SketchSegmentKind::Circle { .. }
                        | SketchSegmentKind::Nurbs(_)
                )
            };
            if !supported(sa) || !supported(sb) {
                return Err(SketchError::InvalidOperation(
                    "tangent constraint requires line, arc, circle, or NURBS segments".to_string(),
                ));
            }
            Ok(())
        }
        SketchConstraint::EqualLength(a, b) => {
            let sa = &sketch.get_segment(a)?.kind;
            let sb = &sketch.get_segment(b)?.kind;
            let supported = |k: &SketchSegmentKind| {
                matches!(
                    k,
                    SketchSegmentKind::Line { .. }
                        | SketchSegmentKind::Arc { .. }
                        | SketchSegmentKind::Circle { .. }
                        | SketchSegmentKind::Nurbs(_)
                )
            };
            if !supported(sa) || !supported(sb) {
                return Err(SketchError::InvalidOperation(
                    "equal-length constraint requires line, arc, circle, or NURBS segments"
                        .to_string(),
                ));
            }
            Ok(())
        }
        SketchConstraint::EqualRadius(a, b) | SketchConstraint::Concentric(a, b) => {
            check_circle_or_arc(a)?;
            check_circle_or_arc(b)
        }
        SketchConstraint::Midpoint(h, s) => {
            check_handle(h)?;
            check_line_or_arc(s)
        }
        SketchConstraint::Symmetric(a, b, axis) => {
            check_handle(a)?;
            check_handle(b)?;
            check_line(axis)
        }
        SketchConstraint::Radius(s, r) => {
            check_radius_seg(s)?;
            if !r.is_finite() || r <= DEGEN_LEN_TOL {
                return Err(SketchError::InvalidOperation(format!(
                    "radius must be finite and positive, got {r}"
                )));
            }
            Ok(())
        }
        SketchConstraint::Diameter(s, d) => {
            check_radius_seg(s)?;
            if !d.is_finite() || d <= 2.0 * DEGEN_LEN_TOL {
                return Err(SketchError::InvalidOperation(format!(
                    "diameter must be finite and positive, got {d}"
                )));
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ScalarExpr {
    Var(usize),
    Const(f64),
}

impl ScalarExpr {
    #[inline]
    pub(crate) fn eval(self, vars: &[f64]) -> f64 {
        match self {
            Self::Var(idx) => vars[idx],
            Self::Const(v) => v,
        }
    }

    #[inline]
    fn push_var(self, out: &mut BTreeSet<usize>) {
        if let Self::Var(idx) = self {
            out.insert(idx);
        }
    }

    #[inline]
    fn add_grad(self, row: &mut Option<&mut Vec<(usize, f64)>>, coeff: f64) {
        if let (Some(buf), Self::Var(idx)) = (row.as_deref_mut(), self) {
            buf.push((idx, coeff));
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PointExpr {
    Cartesian {
        x: ScalarExpr,
        y: ScalarExpr,
    },
    Midpoint {
        ax: ScalarExpr,
        ay: ScalarExpr,
        bx: ScalarExpr,
        by: ScalarExpr,
    },
    ArcPoint {
        cx: ScalarExpr,
        cy: ScalarExpr,
        r: ScalarExpr,
        start_angle: ScalarExpr,
        sweep: ScalarExpr,
        frac: f64,
    },
}

impl PointExpr {
    pub(crate) fn eval(self, vars: &[f64]) -> [f64; 2] {
        match self {
            Self::Cartesian { x, y } => [x.eval(vars), y.eval(vars)],
            Self::Midpoint { ax, ay, bx, by } => [
                0.5 * (ax.eval(vars) + bx.eval(vars)),
                0.5 * (ay.eval(vars) + by.eval(vars)),
            ],
            Self::ArcPoint {
                cx,
                cy,
                r,
                start_angle,
                sweep,
                frac,
            } => {
                let th = start_angle.eval(vars) + frac * sweep.eval(vars);
                let rad = r.eval(vars);
                let (s, c) = th.sin_cos();
                [cx.eval(vars) + rad * c, cy.eval(vars) + rad * s]
            }
        }
    }

    pub(crate) fn collect_vars(self, out: &mut BTreeSet<usize>) {
        match self {
            Self::Cartesian { x, y } => {
                x.push_var(out);
                y.push_var(out);
            }
            Self::Midpoint { ax, ay, bx, by } => {
                ax.push_var(out);
                ay.push_var(out);
                bx.push_var(out);
                by.push_var(out);
            }
            Self::ArcPoint {
                cx,
                cy,
                r,
                start_angle,
                sweep,
                ..
            } => {
                cx.push_var(out);
                cy.push_var(out);
                r.push_var(out);
                start_angle.push_var(out);
                if frac_nonzero(self) {
                    sweep.push_var(out);
                }
            }
        }
    }

    pub(crate) fn eval_and_grad(
        self,
        vars: &[f64],
        gx: f64,
        gy: f64,
        row: &mut Option<&mut Vec<(usize, f64)>>,
    ) -> [f64; 2] {
        match self {
            Self::Cartesian { x, y } => {
                x.add_grad(row, gx);
                y.add_grad(row, gy);
                [x.eval(vars), y.eval(vars)]
            }
            Self::Midpoint { ax, ay, bx, by } => {
                ax.add_grad(row, 0.5 * gx);
                ay.add_grad(row, 0.5 * gy);
                bx.add_grad(row, 0.5 * gx);
                by.add_grad(row, 0.5 * gy);
                [
                    0.5 * (ax.eval(vars) + bx.eval(vars)),
                    0.5 * (ay.eval(vars) + by.eval(vars)),
                ]
            }
            Self::ArcPoint {
                cx,
                cy,
                r,
                start_angle,
                sweep,
                frac,
            } => {
                let th = start_angle.eval(vars) + frac * sweep.eval(vars);
                let rad = r.eval(vars);
                let (s, c) = th.sin_cos();
                let px = cx.eval(vars) + rad * c;
                let py = cy.eval(vars) + rad * s;
                cx.add_grad(row, gx);
                cy.add_grad(row, gy);
                r.add_grad(row, gx * c + gy * s);
                let d_th = -gx * rad * s + gy * rad * c;
                start_angle.add_grad(row, d_th);
                if frac != 0.0 {
                    sweep.add_grad(row, frac * d_th);
                }
                [px, py]
            }
        }
    }
}

#[inline]
fn frac_nonzero(pt: PointExpr) -> bool {
    match pt {
        PointExpr::ArcPoint { frac, .. } => frac != 0.0,
        PointExpr::Cartesian { .. } | PointExpr::Midpoint { .. } => false,
    }
}

#[derive(Debug, Clone, Copy)]
enum CircleExpr {
    Values {
        cx: ScalarExpr,
        cy: ScalarExpr,
        r: ScalarExpr,
    },
}

impl CircleExpr {
    fn collect_vars(self, out: &mut BTreeSet<usize>) {
        let Self::Values { cx, cy, r } = self;
        cx.push_var(out);
        cy.push_var(out);
        r.push_var(out);
    }
}

#[derive(Debug, Clone)]
struct NurbsQuadSample {
    weight: f64,
    base_ctrl: usize,
    r_prime: Vec<f64>,
}

#[derive(Debug, Clone)]
enum LengthSqExpr {
    Line {
        p1: PointExpr,
        p2: PointExpr,
    },
    Arc {
        r: ScalarExpr,
        sweep: ScalarExpr,
    },
    Circle {
        r: ScalarExpr,
    },
    Nurbs {
        ctrl_x: Vec<ScalarExpr>,
        ctrl_y: Vec<ScalarExpr>,
        samples: Vec<NurbsQuadSample>,
    },
}

impl LengthSqExpr {
    fn collect_vars(&self, out: &mut BTreeSet<usize>) {
        match self {
            Self::Line { p1, p2 } => {
                p1.collect_vars(out);
                p2.collect_vars(out);
            }
            Self::Arc { r, sweep } => {
                r.push_var(out);
                sweep.push_var(out);
            }
            Self::Circle { r } => {
                r.push_var(out);
            }
            Self::Nurbs { ctrl_x, ctrl_y, .. } => {
                for x in ctrl_x {
                    x.push_var(out);
                }
                for y in ctrl_y {
                    y.push_var(out);
                }
            }
        }
    }

    fn eval_and_grad(
        &self,
        vars: &[f64],
        scale: f64,
        row: &mut Option<&mut Vec<(usize, f64)>>,
    ) -> f64 {
        match self {
            Self::Line { p1, p2 } => {
                let v1 = p1.eval(vars);
                let v2 = p2.eval(vars);
                let dx = v2[0] - v1[0];
                let dy = v2[1] - v1[1];
                p1.eval_and_grad(vars, -2.0 * scale * dx, -2.0 * scale * dy, row);
                p2.eval_and_grad(vars, 2.0 * scale * dx, 2.0 * scale * dy, row);
                scale * (dx * dx + dy * dy)
            }
            Self::Arc { r, sweep } => {
                let rad = r.eval(vars);
                let sw = sweep.eval(vars);
                r.add_grad(row, scale * 2.0 * rad * sw * sw);
                sweep.add_grad(row, scale * 2.0 * rad * rad * sw);
                scale * (rad * sw) * (rad * sw)
            }
            Self::Circle { r } => {
                let rad = r.eval(vars);
                let tau_sq = TAU * TAU;
                r.add_grad(row, scale * 2.0 * tau_sq * rad);
                scale * tau_sq * rad * rad
            }
            Self::Nurbs {
                ctrl_x,
                ctrl_y,
                samples,
            } => {
                let n_ctrl = ctrl_x.len();
                let mut xs = Vec::with_capacity(n_ctrl);
                let mut ys = Vec::with_capacity(n_ctrl);
                for i in 0..n_ctrl {
                    xs.push(ctrl_x[i].eval(vars));
                    ys.push(ctrl_y[i].eval(vars));
                }
                let need_grad = row.is_some();
                let mut gx = if need_grad {
                    vec![0.0_f64; n_ctrl]
                } else {
                    Vec::new()
                };
                let mut gy = if need_grad {
                    vec![0.0_f64; n_ctrl]
                } else {
                    Vec::new()
                };
                let mut len = 0.0_f64;
                for s in samples {
                    let mut dx = 0.0_f64;
                    let mut dy = 0.0_f64;
                    for (j, &rp) in s.r_prime.iter().enumerate() {
                        let idx = s.base_ctrl + j;
                        dx += rp * xs[idx];
                        dy += rp * ys[idx];
                    }
                    let speed = dx.hypot(dy);
                    len += s.weight * speed;
                    if need_grad && speed > 1e-15 {
                        let fx = s.weight * (dx / speed);
                        let fy = s.weight * (dy / speed);
                        for (j, &rp) in s.r_prime.iter().enumerate() {
                            let idx = s.base_ctrl + j;
                            gx[idx] += fx * rp;
                            gy[idx] += fy * rp;
                        }
                    }
                }
                if need_grad {
                    let coeff = scale * 2.0 * len;
                    for i in 0..n_ctrl {
                        ctrl_x[i].add_grad(row, coeff * gx[i]);
                        ctrl_y[i].add_grad(row, coeff * gy[i]);
                    }
                }
                scale * len * len
            }
        }
    }
}

fn gauss_legendre_16() -> ([f64; 16], [f64; 16]) {
    const N: usize = 16;
    let mut nodes = [0.0_f64; N];
    let mut weights = [0.0_f64; N];
    let m = N / 2;
    for i in 0..m {
        let mut x = (PI * ((i as f64) + 0.75) / ((N as f64) + 0.5)).cos();
        for _ in 0..16 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for k in 2..=N {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let dp = (N as f64) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() <= 1e-16 {
                break;
            }
        }
        let mut p0 = 1.0;
        let mut p1 = x;
        for k in 2..=N {
            let kf = k as f64;
            let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
            p0 = p1;
            p1 = pk;
        }
        let dp = (N as f64) * (x * p1 - p0) / (x * x - 1.0);
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = -x;
        nodes[N - 1 - i] = x;
        weights[i] = w;
        weights[N - 1 - i] = w;
    }
    (nodes, weights)
}

fn precompute_nurbs_length_samples(nc: &NurbsCurve2d) -> Result<Vec<NurbsQuadSample>, SketchError> {
    let p = nc.degree();
    let knots = nc.knots();
    let ctrl = nc.control_points();
    let n = ctrl.len();
    let (t0, t1) = nc.domain();

    let mut breaks = Vec::new();
    breaks.push(t0);
    for &k in knots {
        if k > t0 + 1e-14
            && k < t1 - 1e-14
            && let Some(&last) = breaks.last()
            && (k - last).abs() > 1e-14
        {
            breaks.push(k);
        }
    }
    breaks.push(t1);

    let (nodes, gl_weights) = gauss_legendre_16();
    let mut samples = Vec::with_capacity((breaks.len().saturating_sub(1)) * 16);

    for panel in breaks.windows(2) {
        let ta = panel[0];
        let tb = panel[1];
        if tb - ta <= 1e-14 {
            continue;
        }
        let ht = 0.5 * (tb - ta);
        let ct = 0.5 * (ta + tb);
        for (&xt, &wt) in nodes.iter().zip(gl_weights.iter()) {
            let u = (ct + ht * xt).clamp(t0, t1);
            let span = find_span(n, p, u, knots)
                .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
            let ders = ders_basis_funs(span, u, p, 1, knots)
                .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
            let base = span - p;
            let mut w0 = 0.0_f64;
            let mut w1 = 0.0_f64;
            for j in 0..=p {
                let wj = ctrl[base + j][2];
                w0 += ders[0][j] * wj;
                w1 += ders[1][j] * wj;
            }
            if !w0.is_finite() || w0 <= 0.0 {
                return Err(SketchError::DegenerateGeometry(format!(
                    "non-positive NURBS weight {w0} at u={u}"
                )));
            }
            let inv_w0_sq = 1.0 / (w0 * w0);
            let mut r_prime = Vec::with_capacity(p + 1);
            for j in 0..=p {
                let wj = ctrl[base + j][2];
                r_prime.push((ders[1][j] * wj * w0 - ders[0][j] * wj * w1) * inv_w0_sq);
            }
            samples.push(NurbsQuadSample {
                weight: ht * wt,
                base_ctrl: base,
                r_prime,
            });
        }
    }

    Ok(samples)
}

#[derive(Debug, Clone)]
enum EquationKind {
    FixedScalar {
        var: usize,
        target: f64,
    },
    CoordDiff {
        p1: PointExpr,
        p2: PointExpr,
        axis: usize,
    },
    CoordOffset {
        p1: PointExpr,
        p2: PointExpr,
        axis: usize,
        offset: f64,
    },
    ScalarDiff {
        a: ScalarExpr,
        b: ScalarExpr,
    },
    ScalarTarget {
        a: ScalarExpr,
        target: f64,
    },
    ScalarScaleTarget {
        a: ScalarExpr,
        scale: f64,
        target: f64,
    },
    DistanceSq {
        p1: PointExpr,
        p2: PointExpr,
        dist_sq: f64,
    },
    Parallel {
        l1: (PointExpr, PointExpr),
        l2: (PointExpr, PointExpr),
    },
    Perpendicular {
        l1: (PointExpr, PointExpr),
        l2: (PointExpr, PointExpr),
    },
    Angle {
        l1: (PointExpr, PointExpr),
        l2: (PointExpr, PointExpr),
        sin_theta: f64,
        cos_theta: f64,
    },
    PointOnLine {
        p: PointExpr,
        l: (PointExpr, PointExpr),
    },
    PointOnCircle {
        p: PointExpr,
        c: CircleExpr,
    },
    TangentLineCircle {
        l: (PointExpr, PointExpr),
        c: CircleExpr,
    },
    TangentCircleCircle {
        c1: CircleExpr,
        c2: CircleExpr,
        external: bool,
    },
    EqualLength {
        a: LengthSqExpr,
        b: LengthSqExpr,
    },
    MidpointCoord {
        p: PointExpr,
        seg_a: PointExpr,
        seg_b: PointExpr,
        axis: usize,
    },
    SymmetricMidOnAxis {
        p1: PointExpr,
        p2: PointExpr,
        axis: (PointExpr, PointExpr),
    },
    SymmetricChordPerp {
        p1: PointExpr,
        p2: PointExpr,
        axis: (PointExpr, PointExpr),
    },
}

#[derive(Debug, Clone)]
struct CompiledEquation {
    kind: EquationKind,
    structural_vars: Vec<usize>,
}

impl CompiledEquation {
    fn new(kind: EquationKind) -> Self {
        let mut set = BTreeSet::new();
        match &kind {
            EquationKind::FixedScalar { var, .. } => {
                set.insert(*var);
            }
            EquationKind::CoordDiff { p1, p2, .. }
            | EquationKind::CoordOffset { p1, p2, .. }
            | EquationKind::DistanceSq { p1, p2, .. } => {
                p1.collect_vars(&mut set);
                p2.collect_vars(&mut set);
            }
            EquationKind::ScalarDiff { a, b } => {
                a.push_var(&mut set);
                b.push_var(&mut set);
            }
            EquationKind::ScalarTarget { a, .. } | EquationKind::ScalarScaleTarget { a, .. } => {
                a.push_var(&mut set);
            }
            EquationKind::Parallel { l1, l2 }
            | EquationKind::Perpendicular { l1, l2 }
            | EquationKind::Angle { l1, l2, .. } => {
                l1.0.collect_vars(&mut set);
                l1.1.collect_vars(&mut set);
                l2.0.collect_vars(&mut set);
                l2.1.collect_vars(&mut set);
            }
            EquationKind::PointOnLine { p, l } => {
                p.collect_vars(&mut set);
                l.0.collect_vars(&mut set);
                l.1.collect_vars(&mut set);
            }
            EquationKind::PointOnCircle { p, c } => {
                p.collect_vars(&mut set);
                c.collect_vars(&mut set);
            }
            EquationKind::TangentLineCircle { l, c } => {
                l.0.collect_vars(&mut set);
                l.1.collect_vars(&mut set);
                c.collect_vars(&mut set);
            }
            EquationKind::TangentCircleCircle { c1, c2, .. } => {
                c1.collect_vars(&mut set);
                c2.collect_vars(&mut set);
            }
            EquationKind::EqualLength { a, b } => {
                a.collect_vars(&mut set);
                b.collect_vars(&mut set);
            }
            EquationKind::MidpointCoord {
                p, seg_a, seg_b, ..
            } => {
                p.collect_vars(&mut set);
                seg_a.collect_vars(&mut set);
                seg_b.collect_vars(&mut set);
            }
            EquationKind::SymmetricMidOnAxis { p1, p2, axis }
            | EquationKind::SymmetricChordPerp { p1, p2, axis } => {
                p1.collect_vars(&mut set);
                p2.collect_vars(&mut set);
                axis.0.collect_vars(&mut set);
                axis.1.collect_vars(&mut set);
            }
        }
        Self {
            kind,
            structural_vars: set.into_iter().collect(),
        }
    }

    fn eval_impl(&self, vars: &[f64], mut row: Option<&mut Vec<(usize, f64)>>) -> f64 {
        match &self.kind {
            EquationKind::FixedScalar { var, target } => {
                if let Some(buf) = row.as_deref_mut() {
                    buf.push((*var, 1.0));
                }
                vars[*var] - *target
            }
            EquationKind::CoordDiff { p1, p2, axis } => {
                let (gx, gy) = if *axis == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                let v1 = p1.eval_and_grad(vars, gx, gy, &mut row);
                let v2 = p2.eval_and_grad(vars, -gx, -gy, &mut row);
                v1[*axis] - v2[*axis]
            }
            EquationKind::CoordOffset {
                p1,
                p2,
                axis,
                offset,
            } => {
                let (gx, gy) = if *axis == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                let v1 = p1.eval_and_grad(vars, gx, gy, &mut row);
                let v2 = p2.eval_and_grad(vars, -gx, -gy, &mut row);
                (v1[*axis] - v2[*axis]) - *offset
            }
            EquationKind::ScalarDiff { a, b } => {
                a.add_grad(&mut row, 1.0);
                b.add_grad(&mut row, -1.0);
                a.eval(vars) - b.eval(vars)
            }
            EquationKind::ScalarTarget { a, target } => {
                a.add_grad(&mut row, 1.0);
                a.eval(vars) - *target
            }
            EquationKind::ScalarScaleTarget { a, scale, target } => {
                a.add_grad(&mut row, *scale);
                (*scale) * a.eval(vars) - *target
            }
            EquationKind::DistanceSq { p1, p2, dist_sq } => {
                let v1 = p1.eval(vars);
                let v2 = p2.eval(vars);
                let dx = v1[0] - v2[0];
                let dy = v1[1] - v2[1];
                p1.eval_and_grad(vars, 2.0 * dx, 2.0 * dy, &mut row);
                p2.eval_and_grad(vars, -2.0 * dx, -2.0 * dy, &mut row);
                dx * dx + dy * dy - *dist_sq
            }
            EquationKind::Parallel { l1, l2 } => {
                let a0 = l1.0.eval(vars);
                let a1 = l1.1.eval(vars);
                let b0 = l2.0.eval(vars);
                let b1 = l2.1.eval(vars);
                let dx1 = a1[0] - a0[0];
                let dy1 = a1[1] - a0[1];
                let dx2 = b1[0] - b0[0];
                let dy2 = b1[1] - b0[1];
                l1.0.eval_and_grad(vars, -dy2, dx2, &mut row);
                l1.1.eval_and_grad(vars, dy2, -dx2, &mut row);
                l2.0.eval_and_grad(vars, dy1, -dx1, &mut row);
                l2.1.eval_and_grad(vars, -dy1, dx1, &mut row);
                dx1 * dy2 - dy1 * dx2
            }
            EquationKind::Perpendicular { l1, l2 } => {
                let a0 = l1.0.eval(vars);
                let a1 = l1.1.eval(vars);
                let b0 = l2.0.eval(vars);
                let b1 = l2.1.eval(vars);
                let dx1 = a1[0] - a0[0];
                let dy1 = a1[1] - a0[1];
                let dx2 = b1[0] - b0[0];
                let dy2 = b1[1] - b0[1];
                l1.0.eval_and_grad(vars, -dx2, -dy2, &mut row);
                l1.1.eval_and_grad(vars, dx2, dy2, &mut row);
                l2.0.eval_and_grad(vars, -dx1, -dy1, &mut row);
                l2.1.eval_and_grad(vars, dx1, dy1, &mut row);
                dx1 * dx2 + dy1 * dy2
            }
            EquationKind::Angle {
                l1,
                l2,
                sin_theta,
                cos_theta,
            } => {
                let a0 = l1.0.eval(vars);
                let a1 = l1.1.eval(vars);
                let b0 = l2.0.eval(vars);
                let b1 = l2.1.eval(vars);
                let dx1 = a1[0] - a0[0];
                let dy1 = a1[1] - a0[1];
                let dx2 = b1[0] - b0[0];
                let dy2 = b1[1] - b0[1];
                let s = *sin_theta;
                let c = *cos_theta;
                let g1x = s * dx2 - c * dy2;
                let g1y = s * dy2 + c * dx2;
                let g2x = s * dx1 + c * dy1;
                let g2y = s * dy1 - c * dx1;
                l1.0.eval_and_grad(vars, -g1x, -g1y, &mut row);
                l1.1.eval_and_grad(vars, g1x, g1y, &mut row);
                l2.0.eval_and_grad(vars, -g2x, -g2y, &mut row);
                l2.1.eval_and_grad(vars, g2x, g2y, &mut row);
                s * (dx1 * dx2 + dy1 * dy2) - c * (dx1 * dy2 - dy1 * dx2)
            }
            EquationKind::PointOnLine { p, l } => {
                let pv = p.eval(vars);
                let v1 = l.0.eval(vars);
                let v2 = l.1.eval(vars);
                let dx = v2[0] - v1[0];
                let dy = v2[1] - v1[1];
                let ux = pv[0] - v1[0];
                let uy = pv[1] - v1[1];
                p.eval_and_grad(vars, dy, -dx, &mut row);
                l.0.eval_and_grad(vars, pv[1] - v2[1], v2[0] - pv[0], &mut row);
                l.1.eval_and_grad(vars, v1[1] - pv[1], ux, &mut row);
                ux * dy - uy * dx
            }
            EquationKind::PointOnCircle { p, c } => {
                let CircleExpr::Values { cx, cy, r } = *c;
                let pv = p.eval(vars);
                let cv = [cx.eval(vars), cy.eval(vars)];
                let rad = r.eval(vars);
                let dx = pv[0] - cv[0];
                let dy = pv[1] - cv[1];
                p.eval_and_grad(vars, 2.0 * dx, 2.0 * dy, &mut row);
                cx.add_grad(&mut row, -2.0 * dx);
                cy.add_grad(&mut row, -2.0 * dy);
                r.add_grad(&mut row, -2.0 * rad);
                dx * dx + dy * dy - rad * rad
            }
            EquationKind::TangentLineCircle { l, c } => {
                let CircleExpr::Values { cx, cy, r } = *c;
                let cv = [cx.eval(vars), cy.eval(vars)];
                let rad = r.eval(vars);
                let v1 = l.0.eval(vars);
                let v2 = l.1.eval(vars);
                let dx = v2[0] - v1[0];
                let dy = v2[1] - v1[1];
                let ux = cv[0] - v1[0];
                let uy = cv[1] - v1[1];
                let cross = ux * dy - uy * dx;
                let len_sq = dx * dx + dy * dy;
                let r2 = rad * rad;
                let two_c = 2.0 * cross;
                let two_r2 = 2.0 * r2;
                cx.add_grad(&mut row, two_c * dy);
                cy.add_grad(&mut row, -two_c * dx);
                r.add_grad(&mut row, -2.0 * rad * len_sq);
                l.0.eval_and_grad(
                    vars,
                    two_c * (cv[1] - v2[1]) + two_r2 * dx,
                    two_c * (v2[0] - cv[0]) + two_r2 * dy,
                    &mut row,
                );
                l.1.eval_and_grad(
                    vars,
                    two_c * (v1[1] - cv[1]) - two_r2 * dx,
                    two_c * (cv[0] - v1[0]) - two_r2 * dy,
                    &mut row,
                );
                cross * cross - r2 * len_sq
            }
            EquationKind::TangentCircleCircle { c1, c2, external } => {
                let CircleExpr::Values {
                    cx: cx1,
                    cy: cy1,
                    r: r1,
                } = *c1;
                let CircleExpr::Values {
                    cx: cx2,
                    cy: cy2,
                    r: r2,
                } = *c2;
                let dx = cx1.eval(vars) - cx2.eval(vars);
                let dy = cy1.eval(vars) - cy2.eval(vars);
                let rad1 = r1.eval(vars);
                let rad2 = r2.eval(vars);
                let sum_r = if *external { rad1 + rad2 } else { rad1 - rad2 };
                cx1.add_grad(&mut row, 2.0 * dx);
                cy1.add_grad(&mut row, 2.0 * dy);
                cx2.add_grad(&mut row, -2.0 * dx);
                cy2.add_grad(&mut row, -2.0 * dy);
                r1.add_grad(&mut row, -2.0 * sum_r);
                r2.add_grad(&mut row, if *external { -2.0 * sum_r } else { 2.0 * sum_r });
                dx * dx + dy * dy - sum_r * sum_r
            }
            EquationKind::EqualLength { a, b } => {
                let va = a.eval_and_grad(vars, 1.0, &mut row);
                let vb = b.eval_and_grad(vars, -1.0, &mut row);
                va + vb
            }
            EquationKind::MidpointCoord {
                p,
                seg_a,
                seg_b,
                axis,
            } => {
                let (gx, gy) = if *axis == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                let pv = p.eval_and_grad(vars, gx, gy, &mut row);
                let av = seg_a.eval_and_grad(vars, -0.5 * gx, -0.5 * gy, &mut row);
                let bv = seg_b.eval_and_grad(vars, -0.5 * gx, -0.5 * gy, &mut row);
                pv[*axis] - 0.5 * (av[*axis] + bv[*axis])
            }
            EquationKind::SymmetricMidOnAxis { p1, p2, axis } => {
                let v1 = p1.eval(vars);
                let v2 = p2.eval(vars);
                let a0 = axis.0.eval(vars);
                let a1 = axis.1.eval(vars);
                let mx = 0.5 * (v1[0] + v2[0]);
                let my = 0.5 * (v1[1] + v2[1]);
                let dx = a1[0] - a0[0];
                let dy = a1[1] - a0[1];
                let ux = mx - a0[0];
                let uy = my - a0[1];
                p1.eval_and_grad(vars, 0.5 * dy, -0.5 * dx, &mut row);
                p2.eval_and_grad(vars, 0.5 * dy, -0.5 * dx, &mut row);
                axis.0.eval_and_grad(vars, my - a1[1], a1[0] - mx, &mut row);
                axis.1.eval_and_grad(vars, a0[1] - my, ux, &mut row);
                ux * dy - uy * dx
            }
            EquationKind::SymmetricChordPerp { p1, p2, axis } => {
                let v1 = p1.eval(vars);
                let v2 = p2.eval(vars);
                let a0 = axis.0.eval(vars);
                let a1 = axis.1.eval(vars);
                let wx = v2[0] - v1[0];
                let wy = v2[1] - v1[1];
                let dx = a1[0] - a0[0];
                let dy = a1[1] - a0[1];
                p1.eval_and_grad(vars, -dx, -dy, &mut row);
                p2.eval_and_grad(vars, dx, dy, &mut row);
                axis.0.eval_and_grad(vars, -wx, -wy, &mut row);
                axis.1.eval_and_grad(vars, wx, wy, &mut row);
                wx * dx + wy * dy
            }
        }
    }

    fn eval_residual(&self, vars: &[f64]) -> f64 {
        self.eval_impl(vars, None)
    }

    fn eval_into(&self, vars: &[f64], row: &mut Vec<(usize, f64)>) -> f64 {
        row.clear();
        let res = self.eval_impl(vars, Some(row));
        row.sort_unstable_by_key(|&(col, _)| col);
        res
    }
}

#[derive(Debug, Clone)]
enum SegmentVarSpan {
    Fixed,
    Line(usize),
    Arc(usize),
    Circle(usize),
    Nurbs { base: usize, count: usize },
    Ellipse(usize),
    Slot(usize),
    Polygon(usize),
}

#[derive(Debug, Clone)]
struct NurbsWritebackTemplate {
    degree: usize,
    knots: Vec<f64>,
    weights: Vec<f64>,
}

/// Deterministic compiled system of free scalar variables, constraint equations, and bipartite incidence.
#[derive(Debug, Clone)]
pub struct CompiledSketchSystem {
    /// Active free variable values in deterministic entity-ID order.
    pub vars: Vec<f64>,
    /// Flag per variable indicating a positive circle/arc radius.
    pub is_radius_var: Vec<bool>,
    /// Flag per variable indicating an arc angular sweep in `0 < |sweep| <= TAU`.
    pub is_sweep_var: Vec<bool>,
    /// Back-map from each free variable index to its owning [`SketchEntityRef`].
    pub var_to_entity: Vec<SketchEntityRef>,
    /// Back-map from each compiled scalar equation index to its [`SketchConstraintId`].
    pub eq_to_constraint: Vec<SketchConstraintId>,
    /// Bipartite incidence list: sorted unique active variable indices appearing in each equation.
    pub eq_vars: Vec<Vec<usize>>,
    equations: Vec<CompiledEquation>,
    pt_spans: BTreeMap<SketchPointId, Option<usize>>,
    seg_spans: BTreeMap<SketchSegmentId, SegmentVarSpan>,
    nurbs_templates: BTreeMap<SketchSegmentId, NurbsWritebackTemplate>,
    polygon_sides: BTreeMap<SketchSegmentId, u32>,
}

impl CompiledSketchSystem {
    /// Compiles all non-fixed entities and enabled constraints in `sketch` into equations and variables.
    pub fn compile(sketch: &Sketch2d) -> Result<Self, SketchError> {
        let mut vars = Vec::new();
        let mut is_radius_var = Vec::new();
        let mut is_sweep_var = Vec::new();
        let mut var_to_entity = Vec::new();
        let mut pt_spans = BTreeMap::new();
        let mut seg_spans = BTreeMap::new();
        let mut nurbs_templates = BTreeMap::new();
        let mut polygon_sides = BTreeMap::new();

        for (&pid, pt) in &sketch.points {
            if pt.fixed {
                pt_spans.insert(pid, None);
            } else {
                let base = vars.len();
                vars.extend_from_slice(&pt.xy);
                is_radius_var.extend_from_slice(&[false, false]);
                is_sweep_var.extend_from_slice(&[false, false]);
                var_to_entity.push(SketchEntityRef::Point(pid));
                var_to_entity.push(SketchEntityRef::Point(pid));
                pt_spans.insert(pid, Some(base));
            }
        }

        for (&sid, seg) in &sketch.segments {
            seg.kind.validate()?;
            if seg.fixed {
                seg_spans.insert(sid, SegmentVarSpan::Fixed);
                continue;
            }
            match &seg.kind {
                SketchSegmentKind::Line { start, end } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[start[0], start[1], end[0], end[1]]);
                    is_radius_var.extend_from_slice(&[false, false, false, false]);
                    is_sweep_var.extend_from_slice(&[false, false, false, false]);
                    for _ in 0..4 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Line(base));
                }
                SketchSegmentKind::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[center[0], center[1], *radius, *start_angle, *sweep]);
                    is_radius_var.extend_from_slice(&[false, false, true, false, false]);
                    is_sweep_var.extend_from_slice(&[false, false, false, false, true]);
                    for _ in 0..5 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Arc(base));
                }
                SketchSegmentKind::Circle { center, radius } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[center[0], center[1], *radius]);
                    is_radius_var.extend_from_slice(&[false, false, true]);
                    is_sweep_var.extend_from_slice(&[false, false, false]);
                    for _ in 0..3 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Circle(base));
                }
                SketchSegmentKind::Nurbs(nc) => {
                    let ctrl = nc.control_points();
                    let base = vars.len();
                    let mut weights = Vec::with_capacity(ctrl.len());
                    for &[wu, wv, w] in ctrl {
                        vars.extend_from_slice(&[wu / w, wv / w]);
                        is_radius_var.extend_from_slice(&[false, false]);
                        is_sweep_var.extend_from_slice(&[false, false]);
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                        weights.push(w);
                    }
                    seg_spans.insert(
                        sid,
                        SegmentVarSpan::Nurbs {
                            base,
                            count: ctrl.len(),
                        },
                    );
                    nurbs_templates.insert(
                        sid,
                        NurbsWritebackTemplate {
                            degree: nc.degree(),
                            knots: nc.knots().to_vec(),
                            weights,
                        },
                    );
                }
                SketchSegmentKind::Ellipse {
                    center,
                    major_end,
                    minor_radius,
                } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[
                        center[0],
                        center[1],
                        major_end[0],
                        major_end[1],
                        *minor_radius,
                    ]);
                    is_radius_var.extend_from_slice(&[false, false, false, false, true]);
                    is_sweep_var.extend_from_slice(&[false, false, false, false, false]);
                    for _ in 0..5 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Ellipse(base));
                }
                SketchSegmentKind::Slot {
                    center_a,
                    center_b,
                    radius,
                } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[
                        center_a[0],
                        center_a[1],
                        center_b[0],
                        center_b[1],
                        *radius,
                    ]);
                    is_radius_var.extend_from_slice(&[false, false, false, false, true]);
                    is_sweep_var.extend_from_slice(&[false, false, false, false, false]);
                    for _ in 0..5 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Slot(base));
                }
                SketchSegmentKind::Polygon {
                    center,
                    radius,
                    sides,
                    rotation,
                } => {
                    let base = vars.len();
                    vars.extend_from_slice(&[center[0], center[1], *radius, *rotation]);
                    is_radius_var.extend_from_slice(&[false, false, true, false]);
                    is_sweep_var.extend_from_slice(&[false, false, false, false]);
                    for _ in 0..4 {
                        var_to_entity.push(SketchEntityRef::Segment(sid));
                    }
                    seg_spans.insert(sid, SegmentVarSpan::Polygon(base));
                    polygon_sides.insert(sid, *sides);
                }
            }
        }

        let mut equations = Vec::new();
        let mut eq_to_constraint = Vec::new();

        let builder = ExprBuilder {
            sketch,
            pt_spans: &pt_spans,
            seg_spans: &seg_spans,
            vars: &vars,
        };

        for (&cid, entry) in &sketch.constraints {
            if !entry.enabled || entry.driven {
                continue;
            }
            validate_constraint(sketch, &entry.constraint)?;
            let mut added = Vec::new();
            builder.compile_constraint(&entry.constraint, &mut added)?;
            for eq in added {
                equations.push(eq);
                eq_to_constraint.push(cid);
            }
        }

        let eq_vars: Vec<Vec<usize>> = equations
            .iter()
            .map(|eq| eq.structural_vars.clone())
            .collect();

        Ok(Self {
            vars,
            is_radius_var,
            is_sweep_var,
            var_to_entity,
            eq_to_constraint,
            eq_vars,
            equations,
            pt_spans,
            seg_spans,
            nurbs_templates,
            polygon_sides,
        })
    }

    /// Returns the total number of active scalar variables.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.vars.len()
    }

    /// Returns the total number of compiled scalar equations.
    #[inline]
    pub fn num_equations(&self) -> usize {
        self.equations.len()
    }

    /// Returns all active free variable indices belonging to `entity`.
    pub fn entity_var_indices(&self, entity: SketchEntityRef) -> Vec<usize> {
        match entity {
            SketchEntityRef::Point(pid) => match self.pt_spans.get(&pid).copied().flatten() {
                Some(b) => vec![b, b + 1],
                None => Vec::new(),
            },
            SketchEntityRef::Segment(sid) => match self.seg_spans.get(&sid) {
                Some(SegmentVarSpan::Line(b)) => vec![*b, b + 1, b + 2, b + 3],
                Some(SegmentVarSpan::Arc(b)) => vec![*b, b + 1, b + 2, b + 3, b + 4],
                Some(SegmentVarSpan::Circle(b)) => vec![*b, b + 1, b + 2],
                Some(SegmentVarSpan::Nurbs { base, count }) => {
                    (*base..(*base + 2 * *count)).collect()
                }
                Some(SegmentVarSpan::Ellipse(b)) | Some(SegmentVarSpan::Slot(b)) => {
                    vec![*b, b + 1, b + 2, b + 3, b + 4]
                }
                Some(SegmentVarSpan::Polygon(b)) => vec![*b, b + 1, b + 2, b + 3],
                _ => Vec::new(),
            },
        }
    }

    /// Evaluates the residual vector across all compiled equations at `vars`.
    pub fn eval_residuals(&self, vars: &[f64]) -> Vec<f64> {
        self.equations
            .iter()
            .map(|eq| eq.eval_residual(vars))
            .collect()
    }

    /// Evaluates residual subset `eq_indices` and row-major Jacobian `(m_sub x n_sub)` over `var_indices`.
    pub fn eval_residual_and_jacobian(
        &self,
        vars: &[f64],
        eq_indices: &[usize],
        var_indices: &[usize],
    ) -> (Vec<f64>, Vec<f64>) {
        let n_sub = var_indices.len();
        let m_sub = eq_indices.len();
        let mut global_to_local = vec![None; vars.len()];
        for (local_col, &global_col) in var_indices.iter().enumerate() {
            if global_col < global_to_local.len() {
                global_to_local[global_col] = Some(local_col);
            }
        }
        let mut r_vec = Vec::with_capacity(m_sub);
        let mut j_flat = vec![0.0_f64; m_sub * n_sub];
        let mut row_buf = Vec::new();

        for (local_row, &eq_idx) in eq_indices.iter().enumerate() {
            let res = self.equations[eq_idx].eval_into(vars, &mut row_buf);
            r_vec.push(res);
            let row_offset = local_row * n_sub;
            for &(global_col, coeff) in &row_buf {
                if let Some(local_col) = global_to_local.get(global_col).copied().flatten() {
                    j_flat[row_offset + local_col] += coeff;
                }
            }
        }
        (r_vec, j_flat)
    }

    /// Evaluates a finite-difference Jacobian `(m_sub x n_sub)` for checking analytic derivatives.
    pub fn eval_finite_diff_jacobian(
        &self,
        vars: &[f64],
        eq_indices: &[usize],
        var_indices: &[usize],
        eps: f64,
    ) -> Vec<f64> {
        let m_sub = eq_indices.len();
        let n_sub = var_indices.len();
        let mut j_fd = vec![0.0_f64; m_sub * n_sub];
        let mut perturbed = vars.to_vec();
        let inv_2eps = 0.5 / eps;

        for (local_col, &global_col) in var_indices.iter().enumerate() {
            let orig = vars[global_col];
            perturbed[global_col] = orig + eps;
            let f_plus: Vec<f64> = eq_indices
                .iter()
                .map(|&ei| self.equations[ei].eval_residual(&perturbed))
                .collect();
            perturbed[global_col] = orig - eps;
            let f_minus: Vec<f64> = eq_indices
                .iter()
                .map(|&ei| self.equations[ei].eval_residual(&perturbed))
                .collect();
            perturbed[global_col] = orig;

            for local_row in 0..m_sub {
                j_fd[local_row * n_sub + local_col] =
                    (f_plus[local_row] - f_minus[local_row]) * inv_2eps;
            }
        }
        j_fd
    }

    pub(crate) fn eval_handle_and_grad(
        &self,
        sketch: &Sketch2d,
        handle: PointHandle,
        vars: &[f64],
        row_x: &mut Vec<(usize, f64)>,
        row_y: &mut Vec<(usize, f64)>,
    ) -> Result<[f64; 2], SketchError> {
        let builder = ExprBuilder {
            sketch,
            pt_spans: &self.pt_spans,
            seg_spans: &self.seg_spans,
            vars: &self.vars,
        };
        let expr = builder.point_handle(handle)?;
        row_x.clear();
        row_y.clear();
        let px = expr.eval_and_grad(vars, 1.0, 0.0, &mut Some(row_x));
        let _ = expr.eval_and_grad(vars, 0.0, 1.0, &mut Some(row_y));
        row_x.sort_unstable_by_key(|&(c, _)| c);
        row_y.sort_unstable_by_key(|&(c, _)| c);
        Ok(px)
    }

    /// Writes `self.vars` back into `sketch`'s point and segment geometry.
    pub fn writeback(&self, sketch: &mut Sketch2d) -> Result<(), SketchError> {
        for (&pid, &span) in &self.pt_spans {
            if let Some(b) = span
                && let Some(pt) = sketch.points.get_mut(&pid)
            {
                pt.xy = [self.vars[b], self.vars[b + 1]];
            }
        }
        for (&sid, span) in &self.seg_spans {
            let Some(seg) = sketch.segments.get_mut(&sid) else {
                continue;
            };
            match span {
                SegmentVarSpan::Fixed => {}
                SegmentVarSpan::Line(b) => {
                    seg.kind = SketchSegmentKind::Line {
                        start: [self.vars[*b], self.vars[b + 1]],
                        end: [self.vars[b + 2], self.vars[b + 3]],
                    };
                }
                SegmentVarSpan::Arc(b) => {
                    let radius = self.vars[b + 2];
                    let sweep = self.vars[b + 4];
                    if !radius.is_finite()
                        || radius <= DEGEN_LEN_TOL
                        || !sweep.is_finite()
                        || sweep.abs() <= DEGEN_LEN_TOL
                        || sweep.abs() > TAU + 1e-12
                    {
                        return Err(SketchError::DegenerateGeometry(format!(
                            "solved arc {sid} became degenerate"
                        )));
                    }
                    seg.kind = SketchSegmentKind::Arc {
                        center: [self.vars[*b], self.vars[b + 1]],
                        radius,
                        start_angle: self.vars[b + 3],
                        sweep,
                    };
                }
                SegmentVarSpan::Circle(b) => {
                    let radius = self.vars[b + 2];
                    if !radius.is_finite() || radius <= DEGEN_LEN_TOL {
                        return Err(SketchError::DegenerateGeometry(format!(
                            "solved circle {sid} has non-positive radius"
                        )));
                    }
                    seg.kind = SketchSegmentKind::Circle {
                        center: [self.vars[*b], self.vars[b + 1]],
                        radius,
                    };
                }
                SegmentVarSpan::Nurbs { base, count } => {
                    if let Some(tpl) = self.nurbs_templates.get(&sid) {
                        let mut ctrl = Vec::with_capacity(*count);
                        for (i, &w) in tpl.weights.iter().enumerate() {
                            let u = self.vars[base + 2 * i];
                            let v = self.vars[base + 2 * i + 1];
                            ctrl.push([w * u, w * v, w]);
                        }
                        let nc = NurbsCurve2d::new(tpl.degree, tpl.knots.clone(), ctrl)
                            .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                        seg.kind = SketchSegmentKind::Nurbs(nc);
                    }
                }
                SegmentVarSpan::Ellipse(b) => {
                    let center = [self.vars[*b], self.vars[b + 1]];
                    let major_end = [self.vars[b + 2], self.vars[b + 3]];
                    let minor_radius = self.vars[b + 4];
                    let kind = SketchSegmentKind::Ellipse {
                        center,
                        major_end,
                        minor_radius,
                    };
                    kind.validate()?;
                    seg.kind = kind;
                }
                SegmentVarSpan::Slot(b) => {
                    let center_a = [self.vars[*b], self.vars[b + 1]];
                    let center_b = [self.vars[b + 2], self.vars[b + 3]];
                    let radius = self.vars[b + 4];
                    let kind = SketchSegmentKind::Slot {
                        center_a,
                        center_b,
                        radius,
                    };
                    kind.validate()?;
                    seg.kind = kind;
                }
                SegmentVarSpan::Polygon(b) => {
                    let sides = self.polygon_sides.get(&sid).copied().unwrap_or(3);
                    let kind = SketchSegmentKind::Polygon {
                        center: [self.vars[*b], self.vars[b + 1]],
                        radius: self.vars[b + 2],
                        sides,
                        rotation: self.vars[b + 3],
                    };
                    kind.validate()?;
                    seg.kind = kind;
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if all non-fixed entities and enabled constraints map directly to `cadr::constraints`.
    pub fn can_delegate_to_cadr(&self, sketch: &Sketch2d) -> bool {
        for seg in sketch.segments.values() {
            match seg.kind {
                SketchSegmentKind::Line { .. } | SketchSegmentKind::Circle { .. } => {}
                SketchSegmentKind::Arc { .. }
                | SketchSegmentKind::Nurbs(_)
                | SketchSegmentKind::Ellipse { .. }
                | SketchSegmentKind::Slot { .. }
                | SketchSegmentKind::Polygon { .. } => return false,
            }
        }
        for entry in sketch.constraints.values() {
            if !entry.enabled || entry.driven {
                continue;
            }
            let check_handle = |h: PointHandle| match h {
                PointHandle::SegmentStart(sid) | PointHandle::SegmentEnd(sid) => matches!(
                    sketch.segments.get(&sid).map(|s| &s.kind),
                    Some(SketchSegmentKind::Line { .. })
                ),
                PointHandle::SegmentCenter(sid) => matches!(
                    sketch.segments.get(&sid).map(|s| &s.kind),
                    Some(SketchSegmentKind::Circle { .. })
                ),
                PointHandle::Point(_) => true,
            };
            match entry.constraint {
                SketchConstraint::Fixed(_) => {}
                SketchConstraint::Coincident(a, b) | SketchConstraint::Distance(a, b, _) => {
                    if !check_handle(a) || !check_handle(b) {
                        return false;
                    }
                }
                SketchConstraint::HorizontalDistance(_, _, _)
                | SketchConstraint::VerticalDistance(_, _, _)
                | SketchConstraint::Diameter(_, _) => return false,
                SketchConstraint::Horizontal(s) | SketchConstraint::Vertical(s) => {
                    if !matches!(
                        sketch.segments.get(&s).map(|seg| &seg.kind),
                        Some(SketchSegmentKind::Line { .. })
                    ) {
                        return false;
                    }
                }
                SketchConstraint::Parallel(_, _)
                | SketchConstraint::Perpendicular(_, _)
                | SketchConstraint::Angle(_, _, _) => {}
                SketchConstraint::PointOnLine(h, _) => {
                    if !check_handle(h) {
                        return false;
                    }
                }
                SketchConstraint::PointOnCircle(h, s) => {
                    if !check_handle(h)
                        || !matches!(
                            sketch.segments.get(&s).map(|seg| &seg.kind),
                            Some(SketchSegmentKind::Circle { .. })
                        )
                    {
                        return false;
                    }
                }
                SketchConstraint::Tangent(a, b) => {
                    let ka = sketch.segments.get(&a).map(|seg| &seg.kind);
                    let kb = sketch.segments.get(&b).map(|seg| &seg.kind);
                    let is_line_circle = matches!(
                        (ka, kb),
                        (
                            Some(SketchSegmentKind::Line { .. }),
                            Some(SketchSegmentKind::Circle { .. })
                        ) | (
                            Some(SketchSegmentKind::Circle { .. }),
                            Some(SketchSegmentKind::Line { .. })
                        )
                    );
                    if !is_line_circle {
                        return false;
                    }
                }
                SketchConstraint::EqualLength(a, b) => {
                    let ka = sketch.segments.get(&a).map(|seg| &seg.kind);
                    let kb = sketch.segments.get(&b).map(|seg| &seg.kind);
                    if !matches!(
                        (ka, kb),
                        (
                            Some(SketchSegmentKind::Line { .. }),
                            Some(SketchSegmentKind::Line { .. })
                        )
                    ) {
                        return false;
                    }
                }
                SketchConstraint::EqualRadius(_, _)
                | SketchConstraint::Concentric(_, _)
                | SketchConstraint::Midpoint(_, _)
                | SketchConstraint::Symmetric(_, _, _)
                | SketchConstraint::Radius(_, _) => return false,
            }
        }
        true
    }
}

struct ExprBuilder<'a> {
    sketch: &'a Sketch2d,
    pt_spans: &'a BTreeMap<SketchPointId, Option<usize>>,
    seg_spans: &'a BTreeMap<SketchSegmentId, SegmentVarSpan>,
    vars: &'a [f64],
}

impl ExprBuilder<'_> {
    fn point_handle(&self, handle: PointHandle) -> Result<PointExpr, SketchError> {
        match handle {
            PointHandle::Point(pid) => {
                let pt = self.sketch.get_point(pid)?;
                match self.pt_spans.get(&pid).copied().flatten() {
                    Some(b) => Ok(PointExpr::Cartesian {
                        x: ScalarExpr::Var(b),
                        y: ScalarExpr::Var(b + 1),
                    }),
                    None => Ok(PointExpr::Cartesian {
                        x: ScalarExpr::Const(pt.xy[0]),
                        y: ScalarExpr::Const(pt.xy[1]),
                    }),
                }
            }
            PointHandle::SegmentStart(sid) => self.segment_endpoint(sid, false),
            PointHandle::SegmentEnd(sid) => self.segment_endpoint(sid, true),
            PointHandle::SegmentCenter(sid) => {
                let seg = self.sketch.get_segment(sid)?;
                let span = self
                    .seg_spans
                    .get(&sid)
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                match (&seg.kind, span) {
                    (SketchSegmentKind::Arc { center, .. }, SegmentVarSpan::Fixed)
                    | (SketchSegmentKind::Circle { center, .. }, SegmentVarSpan::Fixed)
                    | (SketchSegmentKind::Ellipse { center, .. }, SegmentVarSpan::Fixed)
                    | (SketchSegmentKind::Polygon { center, .. }, SegmentVarSpan::Fixed) => {
                        Ok(PointExpr::Cartesian {
                            x: ScalarExpr::Const(center[0]),
                            y: ScalarExpr::Const(center[1]),
                        })
                    }
                    (
                        SketchSegmentKind::Slot {
                            center_a, center_b, ..
                        },
                        SegmentVarSpan::Fixed,
                    ) => Ok(PointExpr::Cartesian {
                        x: ScalarExpr::Const(0.5 * (center_a[0] + center_b[0])),
                        y: ScalarExpr::Const(0.5 * (center_a[1] + center_b[1])),
                    }),
                    (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b))
                    | (SketchSegmentKind::Circle { .. }, SegmentVarSpan::Circle(b))
                    | (SketchSegmentKind::Ellipse { .. }, SegmentVarSpan::Ellipse(b))
                    | (SketchSegmentKind::Polygon { .. }, SegmentVarSpan::Polygon(b)) => {
                        Ok(PointExpr::Cartesian {
                            x: ScalarExpr::Var(*b),
                            y: ScalarExpr::Var(b + 1),
                        })
                    }
                    (SketchSegmentKind::Slot { .. }, SegmentVarSpan::Slot(b)) => {
                        Ok(PointExpr::Midpoint {
                            ax: ScalarExpr::Var(*b),
                            ay: ScalarExpr::Var(b + 1),
                            bx: ScalarExpr::Var(b + 2),
                            by: ScalarExpr::Var(b + 3),
                        })
                    }
                    _ => Err(SketchError::InvalidOperation(format!(
                        "{sid} has no center point"
                    ))),
                }
            }
        }
    }

    fn segment_endpoint(
        &self,
        sid: SketchSegmentId,
        is_end: bool,
    ) -> Result<PointExpr, SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        match (&seg.kind, span) {
            (SketchSegmentKind::Line { start, end }, SegmentVarSpan::Fixed) => {
                let p = if is_end { *end } else { *start };
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Const(p[0]),
                    y: ScalarExpr::Const(p[1]),
                })
            }
            (SketchSegmentKind::Line { .. }, SegmentVarSpan::Line(b)) => {
                let off = if is_end { 2 } else { 0 };
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Var(b + off),
                    y: ScalarExpr::Var(b + off + 1),
                })
            }
            (
                SketchSegmentKind::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                },
                SegmentVarSpan::Fixed,
            ) => Ok(PointExpr::ArcPoint {
                cx: ScalarExpr::Const(center[0]),
                cy: ScalarExpr::Const(center[1]),
                r: ScalarExpr::Const(*radius),
                start_angle: ScalarExpr::Const(*start_angle),
                sweep: ScalarExpr::Const(*sweep),
                frac: if is_end { 1.0 } else { 0.0 },
            }),
            (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b)) => Ok(PointExpr::ArcPoint {
                cx: ScalarExpr::Var(*b),
                cy: ScalarExpr::Var(b + 1),
                r: ScalarExpr::Var(b + 2),
                start_angle: ScalarExpr::Var(b + 3),
                sweep: ScalarExpr::Var(b + 4),
                frac: if is_end { 1.0 } else { 0.0 },
            }),
            (SketchSegmentKind::Circle { center, radius }, SegmentVarSpan::Fixed) => {
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Const(center[0] + radius),
                    y: ScalarExpr::Const(center[1]),
                })
            }
            (SketchSegmentKind::Circle { .. }, SegmentVarSpan::Circle(b)) => {
                Ok(PointExpr::ArcPoint {
                    cx: ScalarExpr::Var(*b),
                    cy: ScalarExpr::Var(b + 1),
                    r: ScalarExpr::Var(b + 2),
                    start_angle: ScalarExpr::Const(0.0),
                    sweep: ScalarExpr::Const(0.0),
                    frac: 0.0,
                })
            }
            (SketchSegmentKind::Nurbs(_), SegmentVarSpan::Fixed) => {
                let p = if is_end {
                    seg.kind.end_point()?
                } else {
                    seg.kind.start_point()?
                };
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Const(p[0]),
                    y: ScalarExpr::Const(p[1]),
                })
            }
            (SketchSegmentKind::Nurbs(_), SegmentVarSpan::Nurbs { base, count }) => {
                let idx = if is_end { count - 1 } else { 0 };
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Var(base + 2 * idx),
                    y: ScalarExpr::Var(base + 2 * idx + 1),
                })
            }
            (SketchSegmentKind::Ellipse { major_end, .. }, SegmentVarSpan::Fixed) => {
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Const(major_end[0]),
                    y: ScalarExpr::Const(major_end[1]),
                })
            }
            (SketchSegmentKind::Ellipse { .. }, SegmentVarSpan::Ellipse(b)) => {
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Var(b + 2),
                    y: ScalarExpr::Var(b + 3),
                })
            }
            (
                SketchSegmentKind::Polygon {
                    center,
                    radius,
                    rotation,
                    ..
                },
                SegmentVarSpan::Fixed,
            ) => {
                let (s, c) = rotation.sin_cos();
                Ok(PointExpr::Cartesian {
                    x: ScalarExpr::Const(center[0] + radius * c),
                    y: ScalarExpr::Const(center[1] + radius * s),
                })
            }
            (SketchSegmentKind::Polygon { .. }, SegmentVarSpan::Polygon(b)) => {
                Ok(PointExpr::ArcPoint {
                    cx: ScalarExpr::Var(*b),
                    cy: ScalarExpr::Var(b + 1),
                    r: ScalarExpr::Var(b + 2),
                    start_angle: ScalarExpr::Var(b + 3),
                    sweep: ScalarExpr::Const(0.0),
                    frac: 0.0,
                })
            }
            (SketchSegmentKind::Slot { .. }, _) => Err(SketchError::InvalidOperation(format!(
                "closed slot segment {sid} has no distinct endpoint handle; reference center instead"
            ))),
            _ => Err(SketchError::UnknownEntity(format!("{sid}"))),
        }
    }

    fn nurbs_endpoint_tangent_pair(
        &self,
        sid: SketchSegmentId,
        at_end: bool,
    ) -> Result<(PointExpr, PointExpr), SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        let SketchSegmentKind::Nurbs(nc) = &seg.kind else {
            return Err(SketchError::InvalidOperation(format!(
                "expected NURBS segment, got {sid}"
            )));
        };
        let ctrl = nc.control_points();
        let count = ctrl.len();
        if count < 2 {
            return Err(SketchError::DegenerateGeometry(format!(
                "NURBS {sid} has fewer than 2 control points"
            )));
        }
        let (i0, i1) = if at_end {
            (count - 2, count - 1)
        } else {
            (0, 1)
        };
        match span {
            SegmentVarSpan::Fixed => {
                let p0 = [ctrl[i0][0] / ctrl[i0][2], ctrl[i0][1] / ctrl[i0][2]];
                let p1 = [ctrl[i1][0] / ctrl[i1][2], ctrl[i1][1] / ctrl[i1][2]];
                Ok((
                    PointExpr::Cartesian {
                        x: ScalarExpr::Const(p0[0]),
                        y: ScalarExpr::Const(p0[1]),
                    },
                    PointExpr::Cartesian {
                        x: ScalarExpr::Const(p1[0]),
                        y: ScalarExpr::Const(p1[1]),
                    },
                ))
            }
            SegmentVarSpan::Nurbs { base, .. } => Ok((
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(base + 2 * i0),
                    y: ScalarExpr::Var(base + 2 * i0 + 1),
                },
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(base + 2 * i1),
                    y: ScalarExpr::Var(base + 2 * i1 + 1),
                },
            )),
            _ => Err(SketchError::UnknownEntity(format!("{sid}"))),
        }
    }

    fn line_endpoints(&self, sid: SketchSegmentId) -> Result<(PointExpr, PointExpr), SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        if !matches!(seg.kind, SketchSegmentKind::Line { .. }) {
            return Err(SketchError::InvalidOperation(format!(
                "expected line segment, got {sid}"
            )));
        }
        Ok((
            self.segment_endpoint(sid, false)?,
            self.segment_endpoint(sid, true)?,
        ))
    }

    fn chord_endpoints(&self, sid: SketchSegmentId) -> Result<(PointExpr, PointExpr), SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        match (&seg.kind, span) {
            (SketchSegmentKind::Line { .. }, _) | (SketchSegmentKind::Arc { .. }, _) => Ok((
                self.segment_endpoint(sid, false)?,
                self.segment_endpoint(sid, true)?,
            )),
            (
                SketchSegmentKind::Slot {
                    center_a, center_b, ..
                },
                SegmentVarSpan::Fixed,
            ) => Ok((
                PointExpr::Cartesian {
                    x: ScalarExpr::Const(center_a[0]),
                    y: ScalarExpr::Const(center_a[1]),
                },
                PointExpr::Cartesian {
                    x: ScalarExpr::Const(center_b[0]),
                    y: ScalarExpr::Const(center_b[1]),
                },
            )),
            (SketchSegmentKind::Slot { .. }, SegmentVarSpan::Slot(b)) => Ok((
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(*b),
                    y: ScalarExpr::Var(b + 1),
                },
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(b + 2),
                    y: ScalarExpr::Var(b + 3),
                },
            )),
            (
                SketchSegmentKind::Ellipse {
                    center, major_end, ..
                },
                SegmentVarSpan::Fixed,
            ) => Ok((
                PointExpr::Cartesian {
                    x: ScalarExpr::Const(center[0]),
                    y: ScalarExpr::Const(center[1]),
                },
                PointExpr::Cartesian {
                    x: ScalarExpr::Const(major_end[0]),
                    y: ScalarExpr::Const(major_end[1]),
                },
            )),
            (SketchSegmentKind::Ellipse { .. }, SegmentVarSpan::Ellipse(b)) => Ok((
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(*b),
                    y: ScalarExpr::Var(b + 1),
                },
                PointExpr::Cartesian {
                    x: ScalarExpr::Var(b + 2),
                    y: ScalarExpr::Var(b + 3),
                },
            )),
            _ => Err(SketchError::InvalidOperation(format!(
                "expected line, arc, slot, or ellipse segment, got {sid}"
            ))),
        }
    }

    fn radius_expr(&self, sid: SketchSegmentId) -> Result<ScalarExpr, SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        match (&seg.kind, span) {
            (SketchSegmentKind::Circle { radius, .. }, SegmentVarSpan::Fixed)
            | (SketchSegmentKind::Arc { radius, .. }, SegmentVarSpan::Fixed)
            | (SketchSegmentKind::Slot { radius, .. }, SegmentVarSpan::Fixed)
            | (SketchSegmentKind::Polygon { radius, .. }, SegmentVarSpan::Fixed) => {
                Ok(ScalarExpr::Const(*radius))
            }
            (SketchSegmentKind::Circle { .. }, SegmentVarSpan::Circle(b))
            | (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b)) => Ok(ScalarExpr::Var(b + 2)),
            (SketchSegmentKind::Slot { .. }, SegmentVarSpan::Slot(b)) => Ok(ScalarExpr::Var(b + 4)),
            (SketchSegmentKind::Polygon { .. }, SegmentVarSpan::Polygon(b)) => {
                Ok(ScalarExpr::Var(b + 2))
            }
            _ => Err(SketchError::InvalidOperation(format!(
                "expected circle, arc, slot, or polygon segment, got {sid}"
            ))),
        }
    }

    fn circle_expr(&self, sid: SketchSegmentId) -> Result<CircleExpr, SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        match (&seg.kind, span) {
            (SketchSegmentKind::Circle { center, radius }, SegmentVarSpan::Fixed)
            | (SketchSegmentKind::Arc { center, radius, .. }, SegmentVarSpan::Fixed) => {
                Ok(CircleExpr::Values {
                    cx: ScalarExpr::Const(center[0]),
                    cy: ScalarExpr::Const(center[1]),
                    r: ScalarExpr::Const(*radius),
                })
            }
            (SketchSegmentKind::Circle { .. }, SegmentVarSpan::Circle(b))
            | (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b)) => Ok(CircleExpr::Values {
                cx: ScalarExpr::Var(*b),
                cy: ScalarExpr::Var(b + 1),
                r: ScalarExpr::Var(b + 2),
            }),
            _ => Err(SketchError::InvalidOperation(format!(
                "expected circle or arc segment, got {sid}"
            ))),
        }
    }

    fn length_sq_expr(&self, sid: SketchSegmentId) -> Result<LengthSqExpr, SketchError> {
        let seg = self.sketch.get_segment(sid)?;
        let span = self
            .seg_spans
            .get(&sid)
            .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
        match (&seg.kind, span) {
            (SketchSegmentKind::Line { .. }, _) => {
                let (p1, p2) = self.line_endpoints(sid)?;
                Ok(LengthSqExpr::Line { p1, p2 })
            }
            (SketchSegmentKind::Arc { radius, sweep, .. }, SegmentVarSpan::Fixed) => {
                Ok(LengthSqExpr::Arc {
                    r: ScalarExpr::Const(*radius),
                    sweep: ScalarExpr::Const(*sweep),
                })
            }
            (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b)) => Ok(LengthSqExpr::Arc {
                r: ScalarExpr::Var(b + 2),
                sweep: ScalarExpr::Var(b + 4),
            }),
            (SketchSegmentKind::Circle { radius, .. }, SegmentVarSpan::Fixed) => {
                Ok(LengthSqExpr::Circle {
                    r: ScalarExpr::Const(*radius),
                })
            }
            (SketchSegmentKind::Circle { .. }, SegmentVarSpan::Circle(b)) => {
                Ok(LengthSqExpr::Circle {
                    r: ScalarExpr::Var(b + 2),
                })
            }
            (SketchSegmentKind::Nurbs(nc), SegmentVarSpan::Fixed) => {
                let ctrl = nc.control_points();
                let mut ctrl_x = Vec::with_capacity(ctrl.len());
                let mut ctrl_y = Vec::with_capacity(ctrl.len());
                for &[wu, wv, w] in ctrl {
                    ctrl_x.push(ScalarExpr::Const(wu / w));
                    ctrl_y.push(ScalarExpr::Const(wv / w));
                }
                let samples = precompute_nurbs_length_samples(nc)?;
                Ok(LengthSqExpr::Nurbs {
                    ctrl_x,
                    ctrl_y,
                    samples,
                })
            }
            (SketchSegmentKind::Nurbs(nc), SegmentVarSpan::Nurbs { base, count }) => {
                let mut ctrl_x = Vec::with_capacity(*count);
                let mut ctrl_y = Vec::with_capacity(*count);
                for i in 0..*count {
                    ctrl_x.push(ScalarExpr::Var(base + 2 * i));
                    ctrl_y.push(ScalarExpr::Var(base + 2 * i + 1));
                }
                let samples = precompute_nurbs_length_samples(nc)?;
                Ok(LengthSqExpr::Nurbs {
                    ctrl_x,
                    ctrl_y,
                    samples,
                })
            }
            _ => Err(SketchError::InvalidOperation(format!(
                "equal-length unsupported for {sid}"
            ))),
        }
    }

    fn compile_constraint(
        &self,
        constraint: &SketchConstraint,
        out: &mut Vec<CompiledEquation>,
    ) -> Result<(), SketchError> {
        match *constraint {
            SketchConstraint::Fixed(entity) => match entity {
                SketchEntityRef::Point(pid) => {
                    if let Some(b) = self.pt_spans.get(&pid).copied().flatten() {
                        out.push(CompiledEquation::new(EquationKind::FixedScalar {
                            var: b,
                            target: self.vars[b],
                        }));
                        out.push(CompiledEquation::new(EquationKind::FixedScalar {
                            var: b + 1,
                            target: self.vars[b + 1],
                        }));
                    }
                }
                SketchEntityRef::Segment(sid) => {
                    let (base, count) = match self.seg_spans.get(&sid) {
                        Some(SegmentVarSpan::Line(b)) => (*b, 4),
                        Some(SegmentVarSpan::Arc(b)) => (*b, 5),
                        Some(SegmentVarSpan::Circle(b)) => (*b, 3),
                        Some(SegmentVarSpan::Nurbs { base, count }) => (*base, 2 * *count),
                        Some(SegmentVarSpan::Ellipse(b)) | Some(SegmentVarSpan::Slot(b)) => (*b, 5),
                        Some(SegmentVarSpan::Polygon(b)) => (*b, 4),
                        _ => (0, 0),
                    };
                    for offset in 0..count {
                        let var = base + offset;
                        out.push(CompiledEquation::new(EquationKind::FixedScalar {
                            var,
                            target: self.vars[var],
                        }));
                    }
                }
            },
            SketchConstraint::Coincident(h1, h2) => {
                let p1 = self.point_handle(h1)?;
                let p2 = self.point_handle(h2)?;
                out.push(CompiledEquation::new(EquationKind::CoordDiff {
                    p1,
                    p2,
                    axis: 0,
                }));
                out.push(CompiledEquation::new(EquationKind::CoordDiff {
                    p1,
                    p2,
                    axis: 1,
                }));
            }
            SketchConstraint::Distance(h1, h2, d) => {
                let p1 = self.point_handle(h1)?;
                let p2 = self.point_handle(h2)?;
                out.push(CompiledEquation::new(EquationKind::DistanceSq {
                    p1,
                    p2,
                    dist_sq: d * d,
                }));
            }
            SketchConstraint::HorizontalDistance(h1, h2, d) => {
                let p1 = self.point_handle(h1)?;
                let p2 = self.point_handle(h2)?;
                let v1 = p1.eval(self.vars);
                let v2 = p2.eval(self.vars);
                let signed = if v1[0] - v2[0] < 0.0 { -d } else { d };
                out.push(CompiledEquation::new(EquationKind::CoordOffset {
                    p1,
                    p2,
                    axis: 0,
                    offset: signed,
                }));
            }
            SketchConstraint::VerticalDistance(h1, h2, d) => {
                let p1 = self.point_handle(h1)?;
                let p2 = self.point_handle(h2)?;
                let v1 = p1.eval(self.vars);
                let v2 = p2.eval(self.vars);
                let signed = if v1[1] - v2[1] < 0.0 { -d } else { d };
                out.push(CompiledEquation::new(EquationKind::CoordOffset {
                    p1,
                    p2,
                    axis: 1,
                    offset: signed,
                }));
            }
            SketchConstraint::Horizontal(sid) => {
                let (p1, p2) = self.chord_endpoints(sid)?;
                out.push(CompiledEquation::new(EquationKind::CoordDiff {
                    p1: p2,
                    p2: p1,
                    axis: 1,
                }));
            }
            SketchConstraint::Vertical(sid) => {
                let (p1, p2) = self.chord_endpoints(sid)?;
                out.push(CompiledEquation::new(EquationKind::CoordDiff {
                    p1: p2,
                    p2: p1,
                    axis: 0,
                }));
            }
            SketchConstraint::Parallel(s1, s2) => {
                let l1 = self.line_endpoints(s1)?;
                let l2 = self.line_endpoints(s2)?;
                out.push(CompiledEquation::new(EquationKind::Parallel { l1, l2 }));
            }
            SketchConstraint::Perpendicular(s1, s2) => {
                let l1 = self.line_endpoints(s1)?;
                let l2 = self.line_endpoints(s2)?;
                out.push(CompiledEquation::new(EquationKind::Perpendicular {
                    l1,
                    l2,
                }));
            }
            SketchConstraint::Angle(s1, s2, theta) => {
                let l1 = self.line_endpoints(s1)?;
                let l2 = self.line_endpoints(s2)?;
                out.push(CompiledEquation::new(EquationKind::Angle {
                    l1,
                    l2,
                    sin_theta: theta.sin(),
                    cos_theta: theta.cos(),
                }));
            }
            SketchConstraint::PointOnLine(h, sid) => {
                let p = self.point_handle(h)?;
                let l = self.line_endpoints(sid)?;
                out.push(CompiledEquation::new(EquationKind::PointOnLine { p, l }));
            }
            SketchConstraint::PointOnCircle(h, sid) => {
                let p = self.point_handle(h)?;
                let c = self.circle_expr(sid)?;
                out.push(CompiledEquation::new(EquationKind::PointOnCircle { p, c }));
            }
            SketchConstraint::Tangent(s1, s2) => {
                let k1 = &self.sketch.get_segment(s1)?.kind;
                let k2 = &self.sketch.get_segment(s2)?.kind;
                match (k1, k2) {
                    (SketchSegmentKind::Line { .. }, SketchSegmentKind::Line { .. }) => {
                        let l1 = self.line_endpoints(s1)?;
                        let l2 = self.line_endpoints(s2)?;
                        out.push(CompiledEquation::new(EquationKind::Parallel { l1, l2 }));
                        out.push(CompiledEquation::new(EquationKind::PointOnLine {
                            p: l2.0,
                            l: l1,
                        }));
                    }
                    (
                        SketchSegmentKind::Line { .. },
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. },
                    ) => {
                        let l = self.line_endpoints(s1)?;
                        let c = self.circle_expr(s2)?;
                        out.push(CompiledEquation::new(EquationKind::TangentLineCircle {
                            l,
                            c,
                        }));
                    }
                    (
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. },
                        SketchSegmentKind::Line { .. },
                    ) => {
                        let l = self.line_endpoints(s2)?;
                        let c = self.circle_expr(s1)?;
                        out.push(CompiledEquation::new(EquationKind::TangentLineCircle {
                            l,
                            c,
                        }));
                    }
                    (
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. },
                        SketchSegmentKind::Circle { .. } | SketchSegmentKind::Arc { .. },
                    ) => {
                        let c1_pt = k1.center_point().unwrap_or([0.0, 0.0]);
                        let c2_pt = k2.center_point().unwrap_or([0.0, 0.0]);
                        let r1_val = match k1 {
                            SketchSegmentKind::Circle { radius, .. }
                            | SketchSegmentKind::Arc { radius, .. } => *radius,
                            _ => 0.0,
                        };
                        let r2_val = match k2 {
                            SketchSegmentKind::Circle { radius, .. }
                            | SketchSegmentKind::Arc { radius, .. } => *radius,
                            _ => 0.0,
                        };
                        let d0 = dist2(c1_pt, c2_pt);
                        let external =
                            (d0 - (r1_val + r2_val)).abs() <= (d0 - (r1_val - r2_val).abs()).abs();
                        let c1 = self.circle_expr(s1)?;
                        let c2 = self.circle_expr(s2)?;
                        out.push(CompiledEquation::new(EquationKind::TangentCircleCircle {
                            c1,
                            c2,
                            external,
                        }));
                    }
                    (
                        SketchSegmentKind::Nurbs(_),
                        SketchSegmentKind::Line { start: l0, end: l1 },
                    ) => {
                        let n0 = k1.start_point()?;
                        let n1 = k1.end_point()?;
                        let at_end = point_to_line_seg_dist(n1, *l0, *l1)
                            < point_to_line_seg_dist(n0, *l0, *l1);
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s1, at_end)?;
                        let l_line = self.line_endpoints(s2)?;
                        out.push(CompiledEquation::new(EquationKind::Parallel {
                            l1: l_nurbs,
                            l2: l_line,
                        }));
                    }
                    (
                        SketchSegmentKind::Line { start: l0, end: l1 },
                        SketchSegmentKind::Nurbs(_),
                    ) => {
                        let n0 = k2.start_point()?;
                        let n1 = k2.end_point()?;
                        let at_end = point_to_line_seg_dist(n1, *l0, *l1)
                            < point_to_line_seg_dist(n0, *l0, *l1);
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s2, at_end)?;
                        let l_line = self.line_endpoints(s1)?;
                        out.push(CompiledEquation::new(EquationKind::Parallel {
                            l1: l_line,
                            l2: l_nurbs,
                        }));
                    }
                    (SketchSegmentKind::Nurbs(_), SketchSegmentKind::Arc { .. }) => {
                        let (n_end, a_end) = closest_endpoint_pair(k1, k2)?;
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s1, n_end)?;
                        let arc_center = self.point_handle(PointHandle::SegmentCenter(s2))?;
                        let arc_pt = self.segment_endpoint(s2, a_end)?;
                        out.push(CompiledEquation::new(EquationKind::Perpendicular {
                            l1: l_nurbs,
                            l2: (arc_center, arc_pt),
                        }));
                    }
                    (SketchSegmentKind::Arc { .. }, SketchSegmentKind::Nurbs(_)) => {
                        let (a_end, n_end) = closest_endpoint_pair(k1, k2)?;
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s2, n_end)?;
                        let arc_center = self.point_handle(PointHandle::SegmentCenter(s1))?;
                        let arc_pt = self.segment_endpoint(s1, a_end)?;
                        out.push(CompiledEquation::new(EquationKind::Perpendicular {
                            l1: l_nurbs,
                            l2: (arc_center, arc_pt),
                        }));
                    }
                    (SketchSegmentKind::Nurbs(_), SketchSegmentKind::Circle { center, radius }) => {
                        let n0 = k1.start_point()?;
                        let n1 = k1.end_point()?;
                        let at_end = (dist2(n1, *center) - radius).abs()
                            < (dist2(n0, *center) - radius).abs();
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s1, at_end)?;
                        let circ_center = self.point_handle(PointHandle::SegmentCenter(s2))?;
                        let nurbs_pt = self.segment_endpoint(s1, at_end)?;
                        out.push(CompiledEquation::new(EquationKind::Perpendicular {
                            l1: l_nurbs,
                            l2: (circ_center, nurbs_pt),
                        }));
                    }
                    (SketchSegmentKind::Circle { center, radius }, SketchSegmentKind::Nurbs(_)) => {
                        let n0 = k2.start_point()?;
                        let n1 = k2.end_point()?;
                        let at_end = (dist2(n1, *center) - radius).abs()
                            < (dist2(n0, *center) - radius).abs();
                        let l_nurbs = self.nurbs_endpoint_tangent_pair(s2, at_end)?;
                        let circ_center = self.point_handle(PointHandle::SegmentCenter(s1))?;
                        let nurbs_pt = self.segment_endpoint(s2, at_end)?;
                        out.push(CompiledEquation::new(EquationKind::Perpendicular {
                            l1: l_nurbs,
                            l2: (circ_center, nurbs_pt),
                        }));
                    }
                    (SketchSegmentKind::Nurbs(_), SketchSegmentKind::Nurbs(_)) => {
                        let (e1, e2) = closest_endpoint_pair(k1, k2)?;
                        let l1 = self.nurbs_endpoint_tangent_pair(s1, e1)?;
                        let l2 = self.nurbs_endpoint_tangent_pair(s2, e2)?;
                        out.push(CompiledEquation::new(EquationKind::Parallel { l1, l2 }));
                    }
                    _ => {
                        return Err(SketchError::InvalidOperation(
                            "tangent constraint unsupported for segment pair".to_string(),
                        ));
                    }
                }
            }
            SketchConstraint::EqualLength(s1, s2) => {
                let a = self.length_sq_expr(s1)?;
                let b = self.length_sq_expr(s2)?;
                out.push(CompiledEquation::new(EquationKind::EqualLength { a, b }));
            }
            SketchConstraint::EqualRadius(s1, s2) => {
                let CircleExpr::Values { r: r1, .. } = self.circle_expr(s1)?;
                let CircleExpr::Values { r: r2, .. } = self.circle_expr(s2)?;
                out.push(CompiledEquation::new(EquationKind::ScalarDiff {
                    a: r1,
                    b: r2,
                }));
            }
            SketchConstraint::Concentric(s1, s2) => {
                let CircleExpr::Values {
                    cx: cx1, cy: cy1, ..
                } = self.circle_expr(s1)?;
                let CircleExpr::Values {
                    cx: cx2, cy: cy2, ..
                } = self.circle_expr(s2)?;
                out.push(CompiledEquation::new(EquationKind::ScalarDiff {
                    a: cx1,
                    b: cx2,
                }));
                out.push(CompiledEquation::new(EquationKind::ScalarDiff {
                    a: cy1,
                    b: cy2,
                }));
            }
            SketchConstraint::Midpoint(h, sid) => {
                let p = self.point_handle(h)?;
                let seg = self.sketch.get_segment(sid)?;
                let span = self
                    .seg_spans
                    .get(&sid)
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                match (&seg.kind, span) {
                    (SketchSegmentKind::Line { .. }, _) => {
                        let (seg_a, seg_b) = self.line_endpoints(sid)?;
                        out.push(CompiledEquation::new(EquationKind::MidpointCoord {
                            p,
                            seg_a,
                            seg_b,
                            axis: 0,
                        }));
                        out.push(CompiledEquation::new(EquationKind::MidpointCoord {
                            p,
                            seg_a,
                            seg_b,
                            axis: 1,
                        }));
                    }
                    (
                        SketchSegmentKind::Arc {
                            center,
                            radius,
                            start_angle,
                            sweep,
                        },
                        SegmentVarSpan::Fixed,
                    ) => {
                        let mid = PointExpr::ArcPoint {
                            cx: ScalarExpr::Const(center[0]),
                            cy: ScalarExpr::Const(center[1]),
                            r: ScalarExpr::Const(*radius),
                            start_angle: ScalarExpr::Const(*start_angle),
                            sweep: ScalarExpr::Const(*sweep),
                            frac: 0.5,
                        };
                        out.push(CompiledEquation::new(EquationKind::CoordDiff {
                            p1: p,
                            p2: mid,
                            axis: 0,
                        }));
                        out.push(CompiledEquation::new(EquationKind::CoordDiff {
                            p1: p,
                            p2: mid,
                            axis: 1,
                        }));
                    }
                    (SketchSegmentKind::Arc { .. }, SegmentVarSpan::Arc(b)) => {
                        let mid = PointExpr::ArcPoint {
                            cx: ScalarExpr::Var(*b),
                            cy: ScalarExpr::Var(b + 1),
                            r: ScalarExpr::Var(b + 2),
                            start_angle: ScalarExpr::Var(b + 3),
                            sweep: ScalarExpr::Var(b + 4),
                            frac: 0.5,
                        };
                        out.push(CompiledEquation::new(EquationKind::CoordDiff {
                            p1: p,
                            p2: mid,
                            axis: 0,
                        }));
                        out.push(CompiledEquation::new(EquationKind::CoordDiff {
                            p1: p,
                            p2: mid,
                            axis: 1,
                        }));
                    }
                    _ => {
                        return Err(SketchError::InvalidOperation(format!(
                            "midpoint constraint requires line or arc, got {sid}"
                        )));
                    }
                }
            }
            SketchConstraint::Symmetric(h1, h2, axis_sid) => {
                let p1 = self.point_handle(h1)?;
                let p2 = self.point_handle(h2)?;
                let axis = self.line_endpoints(axis_sid)?;
                out.push(CompiledEquation::new(EquationKind::SymmetricMidOnAxis {
                    p1,
                    p2,
                    axis,
                }));
                out.push(CompiledEquation::new(EquationKind::SymmetricChordPerp {
                    p1,
                    p2,
                    axis,
                }));
            }
            SketchConstraint::Radius(sid, target) => {
                let r = self.radius_expr(sid)?;
                out.push(CompiledEquation::new(EquationKind::ScalarTarget {
                    a: r,
                    target,
                }));
            }
            SketchConstraint::Diameter(sid, target) => {
                let r = self.radius_expr(sid)?;
                out.push(CompiledEquation::new(EquationKind::ScalarScaleTarget {
                    a: r,
                    scale: 2.0,
                    target,
                }));
            }
        }
        Ok(())
    }
}

#[inline]
fn point_to_line_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return dist2(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    dist2(p, [a[0] + t * dx, a[1] + t * dy])
}

fn closest_endpoint_pair(
    a: &SketchSegmentKind,
    b: &SketchSegmentKind,
) -> Result<(bool, bool), SketchError> {
    let a_pts = [a.start_point()?, a.end_point()?];
    let b_pts = [b.start_point()?, b.end_point()?];
    let mut best = (false, false);
    let mut best_d = f64::INFINITY;
    for (ia, &pa) in a_pts.iter().enumerate() {
        for (ib, &pb) in b_pts.iter().enumerate() {
            let d = dist2(pa, pb);
            if d < best_d {
                best_d = d;
                best = (ia == 1, ib == 1);
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_4;

    use super::{CompiledSketchSystem, SketchConstraint};
    use crate::error::SketchError;
    use crate::geometry::Sketch2d;
    use crate::ids::{PointHandle, SketchEntityRef};

    #[test]
    fn analytic_jacobian_matches_finite_differences_across_constraints() -> Result<(), SketchError>
    {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.5, 0.7], false, false)?;
        let p1 = sk.add_point([3.1, 2.2], false, false)?;
        let l0 = sk.add_line([0.2, 0.3], [4.5, 0.9], false, false)?;
        let l1 = sk.add_line([1.1, 2.4], [2.7, 5.1], false, false)?;
        let arc = sk.add_arc([2.0, 1.5], 1.8, 0.25, 1.4, false, false)?;
        let circ = sk.add_circle([6.0, 3.0], 2.3, false, false)?;

        sk.add_constraint(SketchConstraint::Fixed(SketchEntityRef::Point(p0)))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::Point(p0),
            PointHandle::SegmentStart(l0),
        ))?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(p1),
            PointHandle::SegmentEnd(arc),
            2.5,
        ))?;
        sk.add_constraint(SketchConstraint::Horizontal(l0))?;
        sk.add_constraint(SketchConstraint::Vertical(l1))?;
        sk.add_constraint(SketchConstraint::Parallel(l0, l1))?;
        sk.add_constraint(SketchConstraint::Perpendicular(l0, l1))?;
        sk.add_constraint(SketchConstraint::Angle(l0, l1, FRAC_PI_4))?;
        sk.add_constraint(SketchConstraint::PointOnLine(PointHandle::Point(p1), l0))?;
        sk.add_constraint(SketchConstraint::PointOnCircle(PointHandle::Point(p1), arc))?;
        sk.add_constraint(SketchConstraint::Tangent(l0, arc))?;
        sk.add_constraint(SketchConstraint::Tangent(arc, circ))?;
        sk.add_constraint(SketchConstraint::EqualLength(l0, arc))?;
        sk.add_constraint(SketchConstraint::EqualRadius(arc, circ))?;
        sk.add_constraint(SketchConstraint::Concentric(arc, circ))?;
        sk.add_constraint(SketchConstraint::Midpoint(PointHandle::Point(p1), arc))?;
        sk.add_constraint(SketchConstraint::Midpoint(PointHandle::Point(p0), l0))?;
        sk.add_constraint(SketchConstraint::Symmetric(
            PointHandle::Point(p0),
            PointHandle::SegmentEnd(arc),
            l1,
        ))?;
        sk.add_constraint(SketchConstraint::Radius(circ, 2.0))?;

        let compiled = CompiledSketchSystem::compile(&sk)?;
        let eqs: Vec<usize> = (0..compiled.num_equations()).collect();
        let vars: Vec<usize> = (0..compiled.num_vars()).collect();
        let (_, j_ana) = compiled.eval_residual_and_jacobian(&compiled.vars, &eqs, &vars);
        let j_fd = compiled.eval_finite_diff_jacobian(&compiled.vars, &eqs, &vars, 1e-6);

        assert_eq!(j_ana.len(), j_fd.len());
        for (a, b) in j_ana.iter().zip(&j_fd) {
            let tol = 1e-5 * (1.0 + b.abs());
            assert!((a - b).abs() < tol, "analytic {a} != fd {b}");
        }
        Ok(())
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences_for_nurbs_constraints()
    -> Result<(), SketchError> {
        use cadr::nurbs::NurbsCurve2d;

        let mut sk = Sketch2d::xy();
        let line = sk.add_line([0.0, 0.0], [3.0, 1.5], false, false)?;
        let arc = sk.add_arc([6.0, 1.0], 2.0, 0.3, 1.2, false, false)?;
        let circ = sk.add_circle([10.0, 4.0], 2.5, false, false)?;

        // Rational cubic NURBS (non-unit interior weights) to exercise full rational derivative.
        let nc_a = NurbsCurve2d::from_cartesian_weights(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            &[[3.0, 1.5], [4.2, 2.8], [6.5, 3.1], [7.8, 2.0]],
            &[1.0, 1.3, 0.85, 1.0],
        )
        .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
        let nc_b = NurbsCurve2d::from_cartesian_weights(
            3,
            vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            &[[7.8, 2.0], [8.6, 1.4], [9.2, 2.6], [10.4, 3.2], [11.5, 2.1]],
            &[1.0, 1.0, 1.2, 0.9, 1.0],
        )
        .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;

        let n_a = sk.add_nurbs(nc_a, false, false)?;
        let n_b = sk.add_nurbs(nc_b, false, false)?;

        sk.add_constraint(SketchConstraint::Tangent(line, n_a))?;
        sk.add_constraint(SketchConstraint::Tangent(arc, n_a))?;
        sk.add_constraint(SketchConstraint::Tangent(circ, n_b))?;
        sk.add_constraint(SketchConstraint::Tangent(n_a, n_b))?;
        sk.add_constraint(SketchConstraint::EqualLength(n_a, line))?;
        sk.add_constraint(SketchConstraint::EqualLength(n_b, arc))?;

        let compiled = CompiledSketchSystem::compile(&sk)?;
        let eqs: Vec<usize> = (0..compiled.num_equations()).collect();
        let vars: Vec<usize> = (0..compiled.num_vars()).collect();
        let (_, j_ana) = compiled.eval_residual_and_jacobian(&compiled.vars, &eqs, &vars);
        let j_fd = compiled.eval_finite_diff_jacobian(&compiled.vars, &eqs, &vars, 1e-6);

        assert_eq!(j_ana.len(), j_fd.len());
        for (a, b) in j_ana.iter().zip(&j_fd) {
            let tol = 1e-5 * (1.0 + b.abs());
            assert!((a - b).abs() < tol, "analytic {a} != fd {b}");
        }
        Ok(())
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences_for_hv_distance_diameter_slot_polygon()
    -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([4.0, 3.0], false, false)?;
        let circ = sk.add_circle([1.0, 2.0], 2.5, false, false)?;
        let slot = sk.add_slot([2.0, 1.0], [6.0, 2.5], 1.25, false, false)?;
        let poly = sk.add_polygon([8.0, 4.0], 3.0, 6, 0.2, false, false)?;

        sk.add_constraint(SketchConstraint::HorizontalDistance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            5.0,
        ))?;
        sk.add_constraint(SketchConstraint::VerticalDistance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            4.0,
        ))?;
        sk.add_constraint(SketchConstraint::Diameter(circ, 6.0))?;
        sk.add_constraint(SketchConstraint::Diameter(slot, 3.0))?;
        sk.add_constraint(SketchConstraint::Diameter(poly, 7.0))?;

        let compiled = CompiledSketchSystem::compile(&sk)?;
        assert_eq!(compiled.num_equations(), 5);
        let eqs: Vec<usize> = (0..compiled.num_equations()).collect();
        let vars: Vec<usize> = (0..compiled.num_vars()).collect();
        let (_, j_ana) = compiled.eval_residual_and_jacobian(&compiled.vars, &eqs, &vars);
        let j_fd = compiled.eval_finite_diff_jacobian(&compiled.vars, &eqs, &vars, 1e-6);

        assert_eq!(j_ana.len(), j_fd.len());
        for (a, b) in j_ana.iter().zip(&j_fd) {
            let tol = 1e-5 * (1.0 + b.abs());
            assert!((a - b).abs() < tol, "analytic {a} != fd {b}");
        }
        Ok(())
    }

    #[test]
    fn slot_segment_start_and_driven_constraint_compilation() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([3.0, 2.0], false, false)?;
        let driven_id = sk.add_constraint_with_meta(
            SketchConstraint::HorizontalDistance(
                PointHandle::Point(p0),
                PointHandle::Point(p1),
                10.0,
            ),
            true,
            Some("w * 0.5".to_owned()),
        )?;
        assert!(sk.get_constraint(driven_id)?.driven);
        assert_eq!(
            sk.get_constraint(driven_id)?.expr.as_deref(),
            Some("w * 0.5")
        );

        let compiled = CompiledSketchSystem::compile(&sk)?;
        assert_eq!(compiled.num_equations(), 0);

        let slot = sk.add_slot([0.0, 0.0], [4.0, 0.0], 1.0, false, false)?;
        let err = sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentStart(slot),
            PointHandle::Point(p0),
        ));
        assert!(matches!(err, Err(SketchError::InvalidOperation(_))));
        Ok(())
    }
}
