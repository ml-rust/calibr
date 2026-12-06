//! Deterministic 2D object snap (OSNAP), orthogonal constraint, and polar tracking solver.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, TAU};

use serde::{Deserialize, Serialize};

use crate::geometry::{
    DEGEN_LEN_TOL, Sketch2d, SketchSegmentKind, dist2, polygon_boundary_segments,
    slot_boundary_segments,
};
use crate::ids::SketchEntityRef;

const DIST_TIE_TOL: f64 = 1e-9;

/// Supported 2D object snap and drafting constraint targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OsnapKind {
    /// Segment endpoint, standalone point, or polygon vertex.
    Endpoint,
    /// Geometric midpoint of a line, arc, or spline segment.
    Midpoint,
    /// Center of a circle, arc, ellipse, polygon, or slot end.
    Center,
    /// Cardinal quadrant (`0`, `90`, `180`, `270` deg) on a circle, arc, or ellipse axis end.
    Quadrant,
    /// Analytic intersection between two sketch segments.
    Intersection,
    /// Foot of perpendicular from the active anchor (or cursor) onto a segment.
    Perpendicular,
    /// Point of tangency from the active anchor onto a circle or arc.
    Tangent,
    /// Uniform 2D drafting grid intersection.
    Grid,
    /// Orthogonal (`0`/`90`/`180`/`270` deg) cursor projection relative to the active anchor.
    Ortho,
    /// Polar ray tracking at fixed angular increments relative to the active anchor.
    Polar,
}

impl OsnapKind {
    /// Returns the deterministic priority rank (smaller value wins ties).
    #[inline]
    #[must_use]
    pub const fn priority(self) -> u8 {
        match self {
            Self::Endpoint => 0,
            Self::Intersection => 1,
            Self::Midpoint => 2,
            Self::Center => 3,
            Self::Quadrant => 4,
            Self::Perpendicular => 5,
            Self::Tangent => 6,
            Self::Ortho => 7,
            Self::Polar => 8,
            Self::Grid => 9,
        }
    }
}

/// Configuration controlling 2D object snap acquisition, orthogonal lock, and polar tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsnapConfig {
    /// Active set of object snap modes considered during cursor acquisition.
    pub enabled: BTreeSet<OsnapKind>,
    /// Maximum cursor-to-target acquisition radius in sketch units.
    pub aperture_radius: f64,
    /// Uniform grid spacing in sketch units when [`OsnapKind::Grid`] is enabled.
    pub grid_step: f64,
    /// When `true` and an anchor is supplied, constrains unconstrained cursor motion to orthogonal axes.
    pub ortho_enabled: bool,
    /// Optional polar tracking increment in degrees (for example `Some(15.0)` or `Some(45.0)`).
    pub polar_increment_deg: Option<f64>,
}

impl Default for OsnapConfig {
    fn default() -> Self {
        let mut enabled = BTreeSet::new();
        enabled.insert(OsnapKind::Endpoint);
        enabled.insert(OsnapKind::Midpoint);
        enabled.insert(OsnapKind::Center);
        enabled.insert(OsnapKind::Quadrant);
        enabled.insert(OsnapKind::Intersection);
        enabled.insert(OsnapKind::Perpendicular);
        enabled.insert(OsnapKind::Tangent);
        enabled.insert(OsnapKind::Grid);
        Self {
            enabled,
            aperture_radius: 5.0,
            grid_step: 1.0,
            ortho_enabled: false,
            polar_increment_deg: None,
        }
    }
}

/// Resolved 2D snap result returned by [`snap_cursor_2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SnapCandidate {
    /// Snap mode that produced this target.
    pub kind: OsnapKind,
    /// Resolved 2D coordinates `[u, v]` in sketch plane space.
    pub point: [f64; 2],
    /// Euclidean distance from the raw cursor position to `point`.
    pub distance: f64,
    /// Primary sketch entity providing this snap target, if applicable.
    pub entity: Option<SketchEntityRef>,
    /// Secondary sketch entity for pairwise snaps such as [`OsnapKind::Intersection`].
    pub secondary_entity: Option<SketchEntityRef>,
}

/// Evaluates deterministic 2D object snaps, orthogonal locking, polar tracking, and grid snapping.
///
/// Geometric OSNAP targets within `cfg.aperture_radius` always take precedence over orthogonal,
/// polar, and grid snapping. Ties within `1e-9` distance break deterministically by
/// [`OsnapKind::priority`], entity references, and coordinates.
#[must_use]
pub fn snap_cursor_2d(
    sketch: &Sketch2d,
    cursor: [f64; 2],
    anchor: Option<[f64; 2]>,
    cfg: &OsnapConfig,
) -> Option<SnapCandidate> {
    if !cursor[0].is_finite()
        || !cursor[1].is_finite()
        || !cfg.aperture_radius.is_finite()
        || cfg.aperture_radius < 0.0
    {
        return None;
    }
    if let Some(anc) = anchor
        && (!anc[0].is_finite() || !anc[1].is_finite())
    {
        return None;
    }

    let mut candidates = Vec::new();
    let aperture = cfg.aperture_radius;

    // 1. Standalone sketch points (Endpoint).
    if cfg.enabled.contains(&OsnapKind::Endpoint) {
        for (&pid, pt) in &sketch.points {
            push_candidate(
                &mut candidates,
                OsnapKind::Endpoint,
                pt.xy,
                cursor,
                aperture,
                Some(SketchEntityRef::Point(pid)),
                None,
            );
        }
    }

    // 2. Per-segment geometric snaps.
    let mut expanded_primitives: Vec<(SketchEntityRef, Primitive2d)> = Vec::new();
    let need_intersections = cfg.enabled.contains(&OsnapKind::Intersection);

    for (&sid, seg) in &sketch.segments {
        let ent = SketchEntityRef::Segment(sid);
        collect_segment_snaps(&seg.kind, ent, cursor, anchor, cfg, &mut candidates);
        if need_intersections {
            expand_to_primitives(&seg.kind, ent, &mut expanded_primitives);
        }
    }

    // 3. Pairwise analytic segment intersections.
    if need_intersections {
        for i in 0..expanded_primitives.len() {
            for j in (i + 1)..expanded_primitives.len() {
                let (ent_a, prim_a) = expanded_primitives[i];
                let (ent_b, prim_b) = expanded_primitives[j];
                if ent_a == ent_b {
                    continue;
                }
                for pt in intersect_primitives(prim_a, prim_b) {
                    push_candidate(
                        &mut candidates,
                        OsnapKind::Intersection,
                        pt,
                        cursor,
                        aperture,
                        Some(ent_a),
                        Some(ent_b),
                    );
                }
            }
        }
    }

    if !candidates.is_empty() {
        candidates.sort_by(compare_candidates);
        return candidates.into_iter().next();
    }

    // 4. Orthogonal lock (relative to anchor).
    if cfg.ortho_enabled
        && let Some(anc) = anchor
    {
        let dx = cursor[0] - anc[0];
        let dy = cursor[1] - anc[1];
        let snapped = if dx.abs() >= dy.abs() {
            [cursor[0], anc[1]]
        } else {
            [anc[0], cursor[1]]
        };
        return Some(SnapCandidate {
            kind: OsnapKind::Ortho,
            point: snapped,
            distance: dist2(cursor, snapped),
            entity: None,
            secondary_entity: None,
        });
    }

    // 5. Polar tracking (relative to anchor).
    if let Some(inc_deg) = cfg.polar_increment_deg
        && inc_deg.is_finite()
        && inc_deg > 0.0
        && let Some(anc) = anchor
    {
        let dx = cursor[0] - anc[0];
        let dy = cursor[1] - anc[1];
        let r = dx.hypot(dy);
        if r > DEGEN_LEN_TOL {
            let inc_rad = inc_deg.to_radians();
            let raw_ang = dy.atan2(dx);
            let snapped_ang = (raw_ang / inc_rad).round() * inc_rad;
            let (s, c) = snapped_ang.sin_cos();
            let proj = (dx * c + dy * s).max(0.0);
            let snapped = [anc[0] + proj * c, anc[1] + proj * s];
            return Some(SnapCandidate {
                kind: OsnapKind::Polar,
                point: snapped,
                distance: dist2(cursor, snapped),
                entity: None,
                secondary_entity: None,
            });
        }
    }

    // 6. Uniform 2D grid snap.
    if cfg.enabled.contains(&OsnapKind::Grid)
        && cfg.grid_step.is_finite()
        && cfg.grid_step > DEGEN_LEN_TOL
    {
        let step = cfg.grid_step;
        let snapped = [
            (cursor[0] / step).round() * step,
            (cursor[1] / step).round() * step,
        ];
        let d = dist2(cursor, snapped);
        if d <= aperture {
            return Some(SnapCandidate {
                kind: OsnapKind::Grid,
                point: snapped,
                distance: d,
                entity: None,
                secondary_entity: None,
            });
        }
    }

    None
}

fn push_candidate(
    out: &mut Vec<SnapCandidate>,
    kind: OsnapKind,
    point: [f64; 2],
    cursor: [f64; 2],
    aperture: f64,
    entity: Option<SketchEntityRef>,
    secondary_entity: Option<SketchEntityRef>,
) {
    if !point[0].is_finite() || !point[1].is_finite() {
        return;
    }
    let d = dist2(cursor, point);
    if d.is_finite() && d <= aperture {
        out.push(SnapCandidate {
            kind,
            point,
            distance: d,
            entity,
            secondary_entity,
        });
    }
}

fn compare_candidates(a: &SnapCandidate, b: &SnapCandidate) -> Ordering {
    let diff = a.distance - b.distance;
    if diff.abs() > DIST_TIE_TOL {
        return a.distance.total_cmp(&b.distance);
    }
    a.kind
        .priority()
        .cmp(&b.kind.priority())
        .then_with(|| a.entity.cmp(&b.entity))
        .then_with(|| a.secondary_entity.cmp(&b.secondary_entity))
        .then_with(|| a.point[0].total_cmp(&b.point[0]))
        .then_with(|| a.point[1].total_cmp(&b.point[1]))
}

fn collect_segment_snaps(
    kind: &SketchSegmentKind,
    ent: SketchEntityRef,
    cursor: [f64; 2],
    anchor: Option<[f64; 2]>,
    cfg: &OsnapConfig,
    out: &mut Vec<SnapCandidate>,
) {
    let ap = cfg.aperture_radius;
    let want_end = cfg.enabled.contains(&OsnapKind::Endpoint);
    let want_mid = cfg.enabled.contains(&OsnapKind::Midpoint);
    let want_ctr = cfg.enabled.contains(&OsnapKind::Center);
    let want_quad = cfg.enabled.contains(&OsnapKind::Quadrant);
    let want_perp = cfg.enabled.contains(&OsnapKind::Perpendicular);
    let want_tan = cfg.enabled.contains(&OsnapKind::Tangent);

    match kind {
        SketchSegmentKind::Line { start, end } => {
            if want_end {
                push_candidate(
                    out,
                    OsnapKind::Endpoint,
                    *start,
                    cursor,
                    ap,
                    Some(ent),
                    None,
                );
                push_candidate(out, OsnapKind::Endpoint, *end, cursor, ap, Some(ent), None);
            }
            if want_mid {
                let mid = [0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1])];
                push_candidate(out, OsnapKind::Midpoint, mid, cursor, ap, Some(ent), None);
            }
            if want_perp
                && let Some(anc) = anchor
                && let Some(foot) = foot_on_line(anc, *start, *end)
            {
                push_candidate(
                    out,
                    OsnapKind::Perpendicular,
                    foot,
                    cursor,
                    ap,
                    Some(ent),
                    None,
                );
            }
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if want_end {
                let p0 = [
                    center[0] + radius * start_angle.cos(),
                    center[1] + radius * start_angle.sin(),
                ];
                let end_ang = start_angle + sweep;
                let p1 = [
                    center[0] + radius * end_ang.cos(),
                    center[1] + radius * end_ang.sin(),
                ];
                push_candidate(out, OsnapKind::Endpoint, p0, cursor, ap, Some(ent), None);
                push_candidate(out, OsnapKind::Endpoint, p1, cursor, ap, Some(ent), None);
            }
            if want_mid {
                let mid_ang = start_angle + 0.5 * sweep;
                let mid = [
                    center[0] + radius * mid_ang.cos(),
                    center[1] + radius * mid_ang.sin(),
                ];
                push_candidate(out, OsnapKind::Midpoint, mid, cursor, ap, Some(ent), None);
            }
            if want_ctr {
                push_candidate(out, OsnapKind::Center, *center, cursor, ap, Some(ent), None);
            }
            if want_quad {
                for q in 0..4 {
                    let ang = (q as f64) * FRAC_PI_2;
                    if angle_in_arc(ang, *start_angle, *sweep) {
                        let pt = [
                            center[0] + radius * ang.cos(),
                            center[1] + radius * ang.sin(),
                        ];
                        push_candidate(out, OsnapKind::Quadrant, pt, cursor, ap, Some(ent), None);
                    }
                }
            }
            if want_perp && let Some(anc) = anchor {
                for pt in feet_on_circle(anc, *center, *radius) {
                    let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
                    if angle_in_arc(ang, *start_angle, *sweep) {
                        push_candidate(
                            out,
                            OsnapKind::Perpendicular,
                            pt,
                            cursor,
                            ap,
                            Some(ent),
                            None,
                        );
                    }
                }
            }
            if want_tan && let Some(anc) = anchor {
                for pt in tangents_to_circle(anc, *center, *radius) {
                    let ang = (pt[1] - center[1]).atan2(pt[0] - center[0]);
                    if angle_in_arc(ang, *start_angle, *sweep) {
                        push_candidate(out, OsnapKind::Tangent, pt, cursor, ap, Some(ent), None);
                    }
                }
            }
        }
        SketchSegmentKind::Circle { center, radius } => {
            if want_ctr {
                push_candidate(out, OsnapKind::Center, *center, cursor, ap, Some(ent), None);
            }
            if want_quad {
                let quads = [
                    [center[0] + radius, center[1]],
                    [center[0], center[1] + radius],
                    [center[0] - radius, center[1]],
                    [center[0], center[1] - radius],
                ];
                for pt in quads {
                    push_candidate(out, OsnapKind::Quadrant, pt, cursor, ap, Some(ent), None);
                }
            }
            if want_perp && let Some(anc) = anchor {
                for pt in feet_on_circle(anc, *center, *radius) {
                    push_candidate(
                        out,
                        OsnapKind::Perpendicular,
                        pt,
                        cursor,
                        ap,
                        Some(ent),
                        None,
                    );
                }
            }
            if want_tan && let Some(anc) = anchor {
                for pt in tangents_to_circle(anc, *center, *radius) {
                    push_candidate(out, OsnapKind::Tangent, pt, cursor, ap, Some(ent), None);
                }
            }
        }
        SketchSegmentKind::Nurbs(nc) => {
            let (t0, t1) = nc.domain();
            if want_end {
                if let Ok(p0) = nc.eval(t0) {
                    push_candidate(out, OsnapKind::Endpoint, p0, cursor, ap, Some(ent), None);
                }
                if let Ok(p1) = nc.eval(t1) {
                    push_candidate(out, OsnapKind::Endpoint, p1, cursor, ap, Some(ent), None);
                }
            }
            if want_mid && let Ok(pm) = nc.eval(0.5 * (t0 + t1)) {
                push_candidate(out, OsnapKind::Midpoint, pm, cursor, ap, Some(ent), None);
            }
        }
        SketchSegmentKind::Ellipse {
            center,
            major_end,
            minor_radius,
        } => {
            if want_ctr {
                push_candidate(out, OsnapKind::Center, *center, cursor, ap, Some(ent), None);
            }
            if want_quad {
                let dx = major_end[0] - center[0];
                let dy = major_end[1] - center[1];
                let a = dx.hypot(dy);
                if a > DEGEN_LEN_TOL {
                    let ux = dx / a;
                    let uy = dy / a;
                    let vx = -uy;
                    let vy = ux;
                    let quads = [
                        *major_end,
                        [center[0] - dx, center[1] - dy],
                        [center[0] + minor_radius * vx, center[1] + minor_radius * vy],
                        [center[0] - minor_radius * vx, center[1] - minor_radius * vy],
                    ];
                    for pt in quads {
                        push_candidate(out, OsnapKind::Quadrant, pt, cursor, ap, Some(ent), None);
                    }
                }
            }
        }
        SketchSegmentKind::Slot {
            center_a,
            center_b,
            radius,
        } => {
            if want_ctr {
                push_candidate(
                    out,
                    OsnapKind::Center,
                    *center_a,
                    cursor,
                    ap,
                    Some(ent),
                    None,
                );
                push_candidate(
                    out,
                    OsnapKind::Center,
                    *center_b,
                    cursor,
                    ap,
                    Some(ent),
                    None,
                );
            }
            if let Ok(pieces) = slot_boundary_segments(*center_a, *center_b, *radius) {
                for piece in &pieces {
                    collect_segment_snaps(piece, ent, cursor, anchor, cfg, out);
                }
            }
        }
        SketchSegmentKind::Polygon {
            center,
            radius,
            sides,
            rotation,
        } => {
            if want_ctr {
                push_candidate(out, OsnapKind::Center, *center, cursor, ap, Some(ent), None);
            }
            if let Ok(segs) = polygon_boundary_segments(*center, *radius, *sides, *rotation) {
                for seg in &segs {
                    collect_segment_snaps(seg, ent, cursor, anchor, cfg, out);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Primitive2d {
    Line {
        a: [f64; 2],
        b: [f64; 2],
    },
    Arc {
        center: [f64; 2],
        radius: f64,
        start_angle: f64,
        sweep: f64,
    },
    Circle {
        center: [f64; 2],
        radius: f64,
    },
}

fn expand_to_primitives(
    kind: &SketchSegmentKind,
    ent: SketchEntityRef,
    out: &mut Vec<(SketchEntityRef, Primitive2d)>,
) {
    match kind {
        SketchSegmentKind::Line { start, end } => {
            out.push((ent, Primitive2d::Line { a: *start, b: *end }));
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            out.push((
                ent,
                Primitive2d::Arc {
                    center: *center,
                    radius: *radius,
                    start_angle: *start_angle,
                    sweep: *sweep,
                },
            ));
        }
        SketchSegmentKind::Circle { center, radius } => {
            out.push((
                ent,
                Primitive2d::Circle {
                    center: *center,
                    radius: *radius,
                },
            ));
        }
        SketchSegmentKind::Slot {
            center_a,
            center_b,
            radius,
        } => {
            if let Ok(pieces) = slot_boundary_segments(*center_a, *center_b, *radius) {
                for p in &pieces {
                    expand_to_primitives(p, ent, out);
                }
            }
        }
        SketchSegmentKind::Polygon {
            center,
            radius,
            sides,
            rotation,
        } => {
            if let Ok(segs) = polygon_boundary_segments(*center, *radius, *sides, *rotation) {
                for s in &segs {
                    expand_to_primitives(s, ent, out);
                }
            }
        }
        SketchSegmentKind::Nurbs(_) | SketchSegmentKind::Ellipse { .. } => {}
    }
}

fn intersect_primitives(a: Primitive2d, b: Primitive2d) -> Vec<[f64; 2]> {
    match (a, b) {
        (Primitive2d::Line { a: a0, b: a1 }, Primitive2d::Line { a: b0, b: b1 }) => {
            intersect_line_line(a0, a1, b0, b1).into_iter().collect()
        }
        (Primitive2d::Line { a: l0, b: l1 }, Primitive2d::Circle { center, radius })
        | (Primitive2d::Circle { center, radius }, Primitive2d::Line { a: l0, b: l1 }) => {
            intersect_line_circle(l0, l1, center, radius)
        }
        (
            Primitive2d::Line { a: l0, b: l1 },
            Primitive2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
        )
        | (
            Primitive2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            },
            Primitive2d::Line { a: l0, b: l1 },
        ) => intersect_line_circle(l0, l1, center, radius)
            .into_iter()
            .filter(|p| {
                let ang = (p[1] - center[1]).atan2(p[0] - center[0]);
                angle_in_arc(ang, start_angle, sweep)
            })
            .collect(),
        (
            Primitive2d::Circle {
                center: c0,
                radius: r0,
            },
            Primitive2d::Circle {
                center: c1,
                radius: r1,
            },
        ) => intersect_circle_circle(c0, r0, c1, r1),
        (
            Primitive2d::Circle {
                center: c0,
                radius: r0,
            },
            Primitive2d::Arc {
                center: c1,
                radius: r1,
                start_angle,
                sweep,
            },
        )
        | (
            Primitive2d::Arc {
                center: c1,
                radius: r1,
                start_angle,
                sweep,
            },
            Primitive2d::Circle {
                center: c0,
                radius: r0,
            },
        ) => intersect_circle_circle(c0, r0, c1, r1)
            .into_iter()
            .filter(|p| {
                let ang = (p[1] - c1[1]).atan2(p[0] - c1[0]);
                angle_in_arc(ang, start_angle, sweep)
            })
            .collect(),
        (
            Primitive2d::Arc {
                center: c0,
                radius: r0,
                start_angle: s0,
                sweep: sw0,
            },
            Primitive2d::Arc {
                center: c1,
                radius: r1,
                start_angle: s1,
                sweep: sw1,
            },
        ) => intersect_circle_circle(c0, r0, c1, r1)
            .into_iter()
            .filter(|p| {
                let a0 = (p[1] - c0[1]).atan2(p[0] - c0[0]);
                let a1 = (p[1] - c1[1]).atan2(p[0] - c1[0]);
                angle_in_arc(a0, s0, sw0) && angle_in_arc(a1, s1, sw1)
            })
            .collect(),
    }
}

fn intersect_line_line(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> Option<[f64; 2]> {
    let dax = a1[0] - a0[0];
    let day = a1[1] - a0[1];
    let dbx = b1[0] - b0[0];
    let dby = b1[1] - b0[1];
    let denom = dax * dby - day * dbx;
    if denom.abs() <= DEGEN_LEN_TOL {
        return None;
    }
    let rx = b0[0] - a0[0];
    let ry = b0[1] - a0[1];
    let t = (rx * dby - ry * dbx) / denom;
    let u = (rx * day - ry * dax) / denom;
    if (-1e-9..=1.0 + 1e-9).contains(&t) && (-1e-9..=1.0 + 1e-9).contains(&u) {
        let tc = t.clamp(0.0, 1.0);
        Some([a0[0] + tc * dax, a0[1] + tc * day])
    } else {
        None
    }
}

fn intersect_line_circle(
    l0: [f64; 2],
    l1: [f64; 2],
    center: [f64; 2],
    radius: f64,
) -> Vec<[f64; 2]> {
    let dx = l1[0] - l0[0];
    let dy = l1[1] - l0[1];
    let fx = l0[0] - center[0];
    let fy = l0[1] - center[1];
    let a = dx * dx + dy * dy;
    if a <= DEGEN_LEN_TOL {
        return Vec::new();
    }
    let b = 2.0 * (fx * dx + fy * dy);
    let c = fx * fx + fy * fy - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < -1e-12 {
        return Vec::new();
    }
    let sqrt_d = disc.max(0.0).sqrt();
    let mut pts = Vec::new();
    for sign in [-1.0_f64, 1.0_f64] {
        let t = (-b + sign * sqrt_d) / (2.0 * a);
        if (-1e-9..=1.0 + 1e-9).contains(&t) {
            let tc = t.clamp(0.0, 1.0);
            let p = [l0[0] + tc * dx, l0[1] + tc * dy];
            if pts.iter().all(|&q| dist2(p, q) > 1e-9) {
                pts.push(p);
            }
        }
    }
    pts
}

fn intersect_circle_circle(c0: [f64; 2], r0: f64, c1: [f64; 2], r1: f64) -> Vec<[f64; 2]> {
    let dx = c1[0] - c0[0];
    let dy = c1[1] - c0[1];
    let d = dx.hypot(dy);
    if d <= DEGEN_LEN_TOL || d > r0 + r1 + 1e-9 || d < (r0 - r1).abs() - 1e-9 {
        return Vec::new();
    }
    let a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d);
    let h_sq = (r0 * r0 - a * a).max(0.0);
    let h = h_sq.sqrt();
    let mx = c0[0] + a * dx / d;
    let my = c0[1] + a * dy / d;
    if h <= 1e-9 {
        vec![[mx, my]]
    } else {
        let rx = -dy * (h / d);
        let ry = dx * (h / d);
        vec![[mx + rx, my + ry], [mx - rx, my - ry]]
    }
}

fn foot_on_line(pt: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Option<[f64; 2]> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq <= DEGEN_LEN_TOL {
        return None;
    }
    let t = ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / len_sq;
    if (-1e-9..=1.0 + 1e-9).contains(&t) {
        let tc = t.clamp(0.0, 1.0);
        Some([a[0] + tc * dx, a[1] + tc * dy])
    } else {
        None
    }
}

fn feet_on_circle(pt: [f64; 2], center: [f64; 2], radius: f64) -> Vec<[f64; 2]> {
    let dx = pt[0] - center[0];
    let dy = pt[1] - center[1];
    let d = dx.hypot(dy);
    if d <= DEGEN_LEN_TOL {
        return Vec::new();
    }
    let ux = dx / d;
    let uy = dy / d;
    vec![
        [center[0] + radius * ux, center[1] + radius * uy],
        [center[0] - radius * ux, center[1] - radius * uy],
    ]
}

fn tangents_to_circle(anchor: [f64; 2], center: [f64; 2], radius: f64) -> Vec<[f64; 2]> {
    let dx = anchor[0] - center[0];
    let dy = anchor[1] - center[1];
    let d = dx.hypot(dy);
    if d <= radius + 1e-9 {
        return Vec::new();
    }
    let base_ang = dy.atan2(dx);
    let alpha = (radius / d).clamp(-1.0, 1.0).acos();
    let a1 = base_ang + alpha;
    let a2 = base_ang - alpha;
    vec![
        [center[0] + radius * a1.cos(), center[1] + radius * a1.sin()],
        [center[0] + radius * a2.cos(), center[1] + radius * a2.sin()],
    ]
}

fn angle_in_arc(angle: f64, start_angle: f64, sweep: f64) -> bool {
    if sweep.abs() >= TAU - 1e-9 {
        return true;
    }
    let tol = 1e-7;
    if sweep > 0.0 {
        let delta = (angle - start_angle).rem_euclid(TAU);
        delta <= sweep + tol || delta >= TAU - tol
    } else {
        let delta = (start_angle - angle).rem_euclid(TAU);
        delta <= sweep.abs() + tol || delta >= TAU - tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osnap_hits_endpoint_midpoint_center_quadrant_intersection_ortho_and_polar()
    -> Result<(), crate::SketchError> {
        let mut sketch = Sketch2d::xy();
        // Horizontal line from (0, 0) to (20, 0)
        sketch.add_line([0.0, 0.0], [20.0, 0.0], false, false)?;
        // Diagonal line crossing the horizontal line at (10, 0)
        sketch.add_line([10.0, -10.0], [10.0, 10.0], false, false)?;
        // Circle centered at (50, 0) with radius 10
        sketch.add_circle([50.0, 0.0], 10.0, false, false)?;

        let cfg = OsnapConfig {
            aperture_radius: 2.0,
            ..OsnapConfig::default()
        };

        // Endpoint near (0, 0)
        let ep = snap_cursor_2d(&sketch, [0.4, 0.3], None, &cfg);
        assert!(ep.is_some());
        if let Some(c) = ep {
            assert_eq!(c.kind, OsnapKind::Endpoint);
            assert!(dist2(c.point, [0.0, 0.0]) < 1e-12);
        }

        // Intersection at (10, 0) beats Midpoint at (10, 0) deterministically via priority.
        let ix = snap_cursor_2d(&sketch, [10.1, 0.1], None, &cfg);
        assert!(ix.is_some());
        if let Some(c) = ix {
            assert_eq!(c.kind, OsnapKind::Intersection);
            assert!(dist2(c.point, [10.0, 0.0]) < 1e-12);
            assert!(c.secondary_entity.is_some());
        }

        // Midpoint when Intersection is disabled.
        let mut mid_cfg = cfg.clone();
        mid_cfg.enabled.remove(&OsnapKind::Intersection);
        let mp = snap_cursor_2d(&sketch, [10.2, -0.2], None, &mid_cfg);
        assert!(mp.is_some());
        if let Some(c) = mp {
            assert_eq!(c.kind, OsnapKind::Midpoint);
            assert!(dist2(c.point, [10.0, 0.0]) < 1e-12);
        }

        // Center of circle at (50, 0)
        let ctr = snap_cursor_2d(&sketch, [50.3, -0.4], None, &cfg);
        assert!(ctr.is_some());
        if let Some(c) = ctr {
            assert_eq!(c.kind, OsnapKind::Center);
            assert!(dist2(c.point, [50.0, 0.0]) < 1e-12);
        }

        // Quadrant of circle at (50, 10)
        let qd = snap_cursor_2d(&sketch, [50.2, 9.7], None, &cfg);
        assert!(qd.is_some());
        if let Some(c) = qd {
            assert_eq!(c.kind, OsnapKind::Quadrant);
            assert!(dist2(c.point, [50.0, 10.0]) < 1e-12);
        }

        // Perpendicular from anchor (15, 8) onto horizontal line at (15, 0)
        let perp = snap_cursor_2d(&sketch, [15.2, 0.3], Some([15.0, 8.0]), &cfg);
        assert!(perp.is_some());
        if let Some(c) = perp {
            assert_eq!(c.kind, OsnapKind::Perpendicular);
            assert!(dist2(c.point, [15.0, 0.0]) < 1e-12);
        }

        // Tangent from anchor (30, 0) onto circle at (50, 0), r=10:
        // d = 20, alpha = acos(10/20) = 60 deg from (-1, 0), so tangent pts at (45, +/- 5*sqrt(3))
        let tan_y = 5.0 * 3.0_f64.sqrt();
        let tan = snap_cursor_2d(&sketch, [45.1, tan_y - 0.1], Some([30.0, 0.0]), &cfg);
        assert!(tan.is_some());
        if let Some(c) = tan {
            assert_eq!(c.kind, OsnapKind::Tangent);
            assert!(dist2(c.point, [45.0, tan_y]) < 1e-9);
        }

        // Ortho (F8) away from geometry
        let ortho_cfg = OsnapConfig {
            enabled: BTreeSet::new(),
            aperture_radius: 1.0,
            grid_step: 1.0,
            ortho_enabled: true,
            polar_increment_deg: None,
        };
        let ortho = snap_cursor_2d(&sketch, [110.0, 102.0], Some([100.0, 100.0]), &ortho_cfg);
        assert!(ortho.is_some());
        if let Some(c) = ortho {
            assert_eq!(c.kind, OsnapKind::Ortho);
            assert!(dist2(c.point, [110.0, 100.0]) < 1e-12);
        }

        // Polar (45 deg) away from geometry
        let polar_cfg = OsnapConfig {
            enabled: BTreeSet::new(),
            aperture_radius: 1.0,
            grid_step: 1.0,
            ortho_enabled: false,
            polar_increment_deg: Some(45.0),
        };
        let polar = snap_cursor_2d(&sketch, [110.0, 109.0], Some([100.0, 100.0]), &polar_cfg);
        assert!(polar.is_some());
        if let Some(c) = polar {
            assert_eq!(c.kind, OsnapKind::Polar);
            let ang = (c.point[1] - 100.0).atan2(c.point[0] - 100.0).to_degrees();
            assert!((ang - 45.0).abs() < 1e-9);
        }

        Ok(())
    }
}
