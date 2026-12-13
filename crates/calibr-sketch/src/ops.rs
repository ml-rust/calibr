//! Interactive 2D sketch editing operations: trim, extend, offset, fillet, and mirror.

use std::f64::consts::{PI, TAU};

use cadr::nurbs::NurbsCurve2d;

use crate::constraints::SketchConstraint;
use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, Sketch2d, SketchSegmentKind, check_finite2, dist2};
use crate::ids::{PointHandle, SketchSegmentId};
use crate::profile::{
    SNAP_TOL, dedup_circle_params, dedup_sorted_params, point_on_circle_arc_param,
    segment_intersections,
};

/// Trims `seg_id` at the sub-span closest to `pick_uv` against intersections with other segments.
pub fn trim_segment(
    sketch: &mut Sketch2d,
    seg_id: SketchSegmentId,
    pick_uv: [f64; 2],
) -> Result<(), SketchError> {
    check_finite2(pick_uv, "trim pick_uv")?;
    let target = sketch.get_segment(seg_id)?.clone();

    let mut raw_params = Vec::new();
    for (&other_id, other_seg) in &sketch.segments {
        if other_id == seg_id {
            continue;
        }
        for (ta, _, _) in segment_intersections(&target.kind, &other_seg.kind)? {
            raw_params.push(ta);
        }
    }

    match &target.kind {
        SketchSegmentKind::Line { start, end } => {
            let len = dist2(*start, *end);
            let tol = (SNAP_TOL / len.max(1.0)).max(1e-9);
            let interior = interior_sorted_params(&raw_params, tol);
            if interior.is_empty() {
                return Err(SketchError::InvalidOperation(
                    "segment has no interior intersections to trim against".to_string(),
                ));
            }
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let t_pick = (((pick_uv[0] - start[0]) * dx + (pick_uv[1] - start[1]) * dy)
                / (len * len))
                .clamp(0.0, 1.0);
            let (a, b) = pick_trim_interval(&interior, t_pick);
            if a <= tol && b < 1.0 - tol {
                let new_start = target.kind.eval(b)?;
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Line {
                        start: new_start,
                        end: *end,
                    },
                )?;
            } else if a > tol && b >= 1.0 - tol {
                let new_end = target.kind.eval(a)?;
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Line {
                        start: *start,
                        end: new_end,
                    },
                )?;
            } else if a > tol && b < 1.0 - tol {
                let left_end = target.kind.eval(a)?;
                let right_start = target.kind.eval(b)?;
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Line {
                        start: *start,
                        end: left_end,
                    },
                )?;
                sketch.add_segment(
                    SketchSegmentKind::Line {
                        start: right_start,
                        end: *end,
                    },
                    target.fixed,
                    target.is_construction,
                )?;
            } else {
                return Err(SketchError::InvalidOperation(
                    "trim spans entire segment".to_string(),
                ));
            }
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            let len = radius * sweep.abs();
            let tol = (SNAP_TOL / len.max(1.0)).max(1e-9);
            let interior = interior_sorted_params(&raw_params, tol);
            if interior.is_empty() {
                return Err(SketchError::InvalidOperation(
                    "arc has no interior intersections to trim against".to_string(),
                ));
            }
            let t_pick = nearest_arc_param(pick_uv, *center, *start_angle, *sweep);
            let (a, b) = pick_trim_interval(&interior, t_pick);
            if a <= tol && b < 1.0 - tol {
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: start_angle + b * sweep,
                        sweep: (1.0 - b) * sweep,
                    },
                )?;
            } else if a > tol && b >= 1.0 - tol {
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: *start_angle,
                        sweep: a * sweep,
                    },
                )?;
            } else if a > tol && b < 1.0 - tol {
                sketch.set_segment_kind(
                    seg_id,
                    SketchSegmentKind::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: *start_angle,
                        sweep: a * sweep,
                    },
                )?;
                sketch.add_segment(
                    SketchSegmentKind::Arc {
                        center: *center,
                        radius: *radius,
                        start_angle: start_angle + b * sweep,
                        sweep: (1.0 - b) * sweep,
                    },
                    target.fixed,
                    target.is_construction,
                )?;
            } else {
                return Err(SketchError::InvalidOperation(
                    "trim spans entire arc".to_string(),
                ));
            }
        }
        SketchSegmentKind::Circle { center, radius } => {
            let uniq = dedup_circle_params(&raw_params, *radius);
            if uniq.len() < 2 {
                return Err(SketchError::InvalidOperation(
                    "trimming a circle requires at least two intersection points".to_string(),
                ));
            }
            let ang_pick = (pick_uv[1] - center[1])
                .atan2(pick_uv[0] - center[0])
                .rem_euclid(TAU);
            let t_pick = ang_pick / TAU;
            let m = uniq.len();
            let mut seg_idx = m - 1;
            for i in 0..(m - 1) {
                if t_pick >= uniq[i] && t_pick <= uniq[i + 1] {
                    seg_idx = i;
                    break;
                }
            }
            let t_a = uniq[seg_idx];
            let t_b = uniq[(seg_idx + 1) % m];
            let removed_span = if t_b > t_a {
                t_b - t_a
            } else {
                1.0 - t_a + t_b
            };
            let kept_sweep = (1.0 - removed_span) * TAU;
            sketch.set_segment_kind(
                seg_id,
                SketchSegmentKind::Arc {
                    center: *center,
                    radius: *radius,
                    start_angle: t_b * TAU,
                    sweep: kept_sweep,
                },
            )?;
        }
        SketchSegmentKind::Nurbs(_)
        | SketchSegmentKind::Ellipse { .. }
        | SketchSegmentKind::Slot { .. }
        | SketchSegmentKind::Polygon { .. } => {
            return Err(SketchError::InvalidOperation(
                "trim_segment supports line, arc, and circle segments only".to_string(),
            ));
        }
    }

    sketch.mark_dirty();
    Ok(())
}

/// Extends `seg_id` past its start (`from_end = false`) or end (`from_end = true`) to the
/// nearest intersecting segment in `sketch`.
pub fn extend_segment(
    sketch: &mut Sketch2d,
    seg_id: SketchSegmentId,
    from_end: bool,
) -> Result<(), SketchError> {
    let target = sketch.get_segment(seg_id)?.clone();
    match target.kind {
        SketchSegmentKind::Line { start, end } => {
            let p0 = if from_end { end } else { start };
            let other = if from_end { start } else { end };
            let len = dist2(p0, other);
            if len <= DEGEN_LEN_TOL {
                return Err(SketchError::DegenerateGeometry(
                    "cannot extend zero-length line".to_string(),
                ));
            }
            let dir = [(p0[0] - other[0]) / len, (p0[1] - other[1]) / len];
            let mut best_s: Option<f64> = None;

            for (&other_id, other_seg) in &sketch.segments {
                if other_id == seg_id {
                    continue;
                }
                for s in ray_segment_hits(p0, dir, &other_seg.kind)? {
                    if s > 1e-7 && best_s.is_none_or(|b| s < b) {
                        best_s = Some(s);
                    }
                }
            }

            let s = best_s.ok_or_else(|| {
                SketchError::InvalidOperation(
                    "no boundary intersection found along extension ray".to_string(),
                )
            })?;
            let hit = [p0[0] + s * dir[0], p0[1] + s * dir[1]];
            let new_kind = if from_end {
                SketchSegmentKind::Line { start, end: hit }
            } else {
                SketchSegmentKind::Line { start: hit, end }
            };
            sketch.set_segment_kind(seg_id, new_kind)?;
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if sweep.abs() >= TAU - 1e-7 {
                return Err(SketchError::InvalidOperation(
                    "cannot extend full-sweep arc".to_string(),
                ));
            }
            let dir_sign = if from_end {
                sweep.signum()
            } else {
                -sweep.signum()
            };
            let base_ang = if from_end {
                start_angle + sweep
            } else {
                start_angle
            };
            let max_delta = TAU - sweep.abs();
            let circle = SketchSegmentKind::Circle { center, radius };
            let mut best_delta: Option<f64> = None;

            for (&other_id, other_seg) in &sketch.segments {
                if other_id == seg_id {
                    continue;
                }
                for (ta, _, _) in segment_intersections(&circle, &other_seg.kind)? {
                    let ang = ta * TAU;
                    let delta = if dir_sign > 0.0 {
                        (ang - base_ang).rem_euclid(TAU)
                    } else {
                        (base_ang - ang).rem_euclid(TAU)
                    };
                    if delta > 1e-7 / radius.max(1.0)
                        && delta <= max_delta + 1e-7
                        && best_delta.is_none_or(|b| delta < b)
                    {
                        best_delta = Some(delta.min(max_delta));
                    }
                }
            }

            let delta = best_delta.ok_or_else(|| {
                SketchError::InvalidOperation(
                    "no boundary intersection found along arc extension".to_string(),
                )
            })?;
            let (new_start, new_sweep) = if from_end {
                (start_angle, sweep + sweep.signum() * delta)
            } else {
                (
                    start_angle - sweep.signum() * delta,
                    sweep + sweep.signum() * delta,
                )
            };
            sketch.set_segment_kind(
                seg_id,
                SketchSegmentKind::Arc {
                    center,
                    radius,
                    start_angle: new_start,
                    sweep: new_sweep,
                },
            )?;
        }
        _ => {
            return Err(SketchError::InvalidOperation(
                "extend_segment supports line and arc segments only".to_string(),
            ));
        }
    }

    sketch.mark_dirty();
    Ok(())
}

/// Creates parallel offset copies of `seg_ids` shifted by signed `distance` along their right-hand
/// normals (positive expands CCW loops/circles; negative insets), mitering connected corners.
pub fn offset_segments(
    sketch: &mut Sketch2d,
    seg_ids: &[SketchSegmentId],
    distance: f64,
) -> Result<Vec<SketchSegmentId>, SketchError> {
    if !distance.is_finite() || distance.abs() <= DEGEN_LEN_TOL {
        return Err(SketchError::InvalidOperation(format!(
            "offset distance must be finite and non-zero, got {distance}"
        )));
    }
    if seg_ids.is_empty() {
        return Err(SketchError::InvalidOperation(
            "offset_segments requires at least one segment".to_string(),
        ));
    }

    let mut originals = Vec::with_capacity(seg_ids.len());
    for &sid in seg_ids {
        originals.push(sketch.get_segment(sid)?.clone());
    }

    let mut offset_kinds = Vec::with_capacity(originals.len());
    for seg in &originals {
        let kind = match &seg.kind {
            SketchSegmentKind::Line { start, end } => {
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let len = dx.hypot(dy);
                if len <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(
                        "cannot offset zero-length line".to_string(),
                    ));
                }
                // Right-hand unit normal: [dy/len, -dx/len].
                let nx = dy / len;
                let ny = -dx / len;
                SketchSegmentKind::Line {
                    start: [start[0] + distance * nx, start[1] + distance * ny],
                    end: [end[0] + distance * nx, end[1] + distance * ny],
                }
            }
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let delta_r = if *sweep >= 0.0 { distance } else { -distance };
                let new_r = radius + delta_r;
                if new_r <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "offset distance {distance} collapses arc radius {radius}"
                    )));
                }
                SketchSegmentKind::Arc {
                    center: *center,
                    radius: new_r,
                    start_angle: *start_angle,
                    sweep: *sweep,
                }
            }
            SketchSegmentKind::Circle { center, radius } => {
                let new_r = radius + distance;
                if new_r <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "offset distance {distance} collapses circle radius {radius}"
                    )));
                }
                SketchSegmentKind::Circle {
                    center: *center,
                    radius: new_r,
                }
            }
            SketchSegmentKind::Slot {
                center_a,
                center_b,
                radius,
            } => {
                let new_r = radius + distance;
                if new_r <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "offset distance {distance} collapses slot radius {radius}"
                    )));
                }
                SketchSegmentKind::Slot {
                    center_a: *center_a,
                    center_b: *center_b,
                    radius: new_r,
                }
            }
            SketchSegmentKind::Polygon {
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
                let cos_half = (PI / (*sides as f64)).cos();
                let new_r = radius + distance / cos_half.max(1e-6);
                if new_r <= DEGEN_LEN_TOL {
                    return Err(SketchError::DegenerateGeometry(format!(
                        "offset distance {distance} collapses polygon radius {radius}"
                    )));
                }
                SketchSegmentKind::Polygon {
                    center: *center,
                    radius: new_r,
                    sides: *sides,
                    rotation: *rotation,
                }
            }
            SketchSegmentKind::Nurbs(_) | SketchSegmentKind::Ellipse { .. } => {
                return Err(SketchError::InvalidOperation(
                    "offset_segments does not support NURBS or ellipse segments directly"
                        .to_string(),
                ));
            }
        };
        offset_kinds.push(kind);
    }

    // Miter connected consecutive line corners (including closed loop wrap-around).
    let m = originals.len();
    if m >= 2 {
        for i in 0..m {
            let j = (i + 1) % m;
            let orig_end = originals[i].kind.end_point()?;
            let orig_start = originals[j].kind.start_point()?;
            if dist2(orig_end, orig_start) > 1e-7 {
                continue;
            }
            if let (
                &SketchSegmentKind::Line { start: a0, end: a1 },
                &SketchSegmentKind::Line { start: b0, end: b1 },
            ) = (&offset_kinds[i], &offset_kinds[j])
                && let Some(corner) = intersect_infinite_lines(a0, a1, b0, b1)
            {
                offset_kinds[i] = SketchSegmentKind::Line {
                    start: a0,
                    end: corner,
                };
                offset_kinds[j] = SketchSegmentKind::Line {
                    start: corner,
                    end: b1,
                };
            }
        }
    }

    let mut new_ids = Vec::with_capacity(m);
    for (orig, kind) in originals.iter().zip(offset_kinds) {
        let id = sketch.add_segment(kind, false, orig.is_construction)?;
        new_ids.push(id);
    }
    sketch.mark_dirty();
    Ok(new_ids)
}

/// Fillets the corner between two line segments `seg_a` and `seg_b` with an exact tangent arc of
/// `radius`, trimming both lines back to the tangent points and returning the new arc's ID.
pub fn fillet_corner(
    sketch: &mut Sketch2d,
    seg_a: SketchSegmentId,
    seg_b: SketchSegmentId,
    radius: f64,
) -> Result<SketchSegmentId, SketchError> {
    if seg_a == seg_b {
        return Err(SketchError::InvalidOperation(
            "fillet_corner requires two distinct segments".to_string(),
        ));
    }
    if !radius.is_finite() || radius <= DEGEN_LEN_TOL {
        return Err(SketchError::InvalidOperation(format!(
            "fillet radius must be finite and positive, got {radius}"
        )));
    }

    let sa = sketch.get_segment(seg_a)?.clone();
    let sb = sketch.get_segment(seg_b)?.clone();
    let (
        SketchSegmentKind::Line { start: a0, end: a1 },
        SketchSegmentKind::Line { start: b0, end: b1 },
    ) = (&sa.kind, &sb.kind)
    else {
        return Err(SketchError::InvalidOperation(
            "fillet_corner requires two line segments".to_string(),
        ));
    };

    let CornerResolution {
        corner,
        a_at_end,
        other_a,
        b_at_end,
        other_b,
    } = resolve_corner_lines(*a0, *a1, *b0, *b1)?;

    let va = [other_a[0] - corner[0], other_a[1] - corner[1]];
    let vb = [other_b[0] - corner[0], other_b[1] - corner[1]];
    let len_a = va[0].hypot(va[1]);
    let len_b = vb[0].hypot(vb[1]);
    if len_a <= DEGEN_LEN_TOL || len_b <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(
            "fillet segment has zero length from corner".to_string(),
        ));
    }
    let ua = [va[0] / len_a, va[1] / len_a];
    let ub = [vb[0] / len_b, vb[1] / len_b];
    let dot = (ua[0] * ub[0] + ua[1] * ub[1]).clamp(-1.0, 1.0);
    let cross = ua[0] * ub[1] - ua[1] * ub[0];
    if cross.abs() <= 1e-9 {
        return Err(SketchError::DegenerateGeometry(
            "cannot fillet collinear or parallel lines".to_string(),
        ));
    }

    let half_theta = 0.5 * dot.acos();
    let setback = radius / half_theta.tan();
    if setback >= len_a - 1e-9 || setback >= len_b - 1e-9 {
        return Err(SketchError::InvalidOperation(
            "fillet radius is too large for the corner segment lengths".to_string(),
        ));
    }

    let t_a = [corner[0] + setback * ua[0], corner[1] + setback * ua[1]];
    let t_b = [corner[0] + setback * ub[0], corner[1] + setback * ub[1]];

    let bis = [ua[0] + ub[0], ua[1] + ub[1]];
    let bis_len = bis[0].hypot(bis[1]);
    let u_bis = [bis[0] / bis_len, bis[1] / bis_len];
    let dist_c = radius / half_theta.sin();
    let center = [corner[0] + dist_c * u_bis[0], corner[1] + dist_c * u_bis[1]];

    let ang_a = (t_a[1] - center[1]).atan2(t_a[0] - center[0]);
    let ang_b = (t_b[1] - center[1]).atan2(t_b[0] - center[0]);
    let mut sweep = (ang_b - ang_a).rem_euclid(TAU);
    if sweep > PI {
        sweep -= TAU;
    }

    let new_a = if a_at_end {
        SketchSegmentKind::Line {
            start: other_a,
            end: t_a,
        }
    } else {
        SketchSegmentKind::Line {
            start: t_a,
            end: other_a,
        }
    };
    let new_b = if b_at_end {
        SketchSegmentKind::Line {
            start: other_b,
            end: t_b,
        }
    } else {
        SketchSegmentKind::Line {
            start: t_b,
            end: other_b,
        }
    };

    sketch.set_segment_kind(seg_a, new_a)?;
    sketch.set_segment_kind(seg_b, new_b)?;
    let arc_id = sketch.add_arc(
        center,
        radius,
        ang_a,
        sweep,
        false,
        sa.is_construction && sb.is_construction,
    )?;
    sketch.mark_dirty();
    Ok(arc_id)
}

/// Mirrors `seg_ids` across line segment `axis_seg`, optionally attaching `Symmetric` (and
/// `EqualRadius` for circles/arcs) constraints linking each source and mirrored segment.
pub fn mirror_entities(
    sketch: &mut Sketch2d,
    seg_ids: &[SketchSegmentId],
    axis_seg: SketchSegmentId,
    add_symmetry: bool,
) -> Result<Vec<SketchSegmentId>, SketchError> {
    let axis = sketch.get_segment(axis_seg)?.clone();
    let SketchSegmentKind::Line {
        start: ax0,
        end: ax1,
    } = axis.kind
    else {
        return Err(SketchError::InvalidOperation(format!(
            "mirror axis {axis_seg} must be a line segment"
        )));
    };
    let dx = ax1[0] - ax0[0];
    let dy = ax1[1] - ax0[1];
    let len = dx.hypot(dy);
    if len <= DEGEN_LEN_TOL {
        return Err(SketchError::DegenerateGeometry(
            "mirror axis line has zero length".to_string(),
        ));
    }
    let nx = -dy / len;
    let ny = dx / len;
    let reflect = |p: [f64; 2]| -> [f64; 2] {
        let d = (p[0] - ax0[0]) * nx + (p[1] - ax0[1]) * ny;
        [p[0] - 2.0 * d * nx, p[1] - 2.0 * d * ny]
    };

    let mut originals = Vec::with_capacity(seg_ids.len());
    for &sid in seg_ids {
        originals.push((sid, sketch.get_segment(sid)?.clone()));
    }

    let mut created = Vec::with_capacity(originals.len());
    for (orig_id, orig_seg) in originals {
        let mirrored_kind = match &orig_seg.kind {
            SketchSegmentKind::Line { start, end } => SketchSegmentKind::Line {
                start: reflect(*start),
                end: reflect(*end),
            },
            SketchSegmentKind::Arc {
                center,
                radius,
                start_angle: _,
                sweep,
            } => {
                let c_ref = reflect(*center);
                let p_start_ref = reflect(orig_seg.kind.start_point()?);
                let new_start_angle = (p_start_ref[1] - c_ref[1]).atan2(p_start_ref[0] - c_ref[0]);
                SketchSegmentKind::Arc {
                    center: c_ref,
                    radius: *radius,
                    start_angle: new_start_angle,
                    sweep: -*sweep,
                }
            }
            SketchSegmentKind::Circle { center, radius } => SketchSegmentKind::Circle {
                center: reflect(*center),
                radius: *radius,
            },
            SketchSegmentKind::Nurbs(nc) => {
                let ctrl: Vec<[f64; 3]> = nc
                    .control_points()
                    .iter()
                    .map(|&[wu, wv, w]| {
                        let r = reflect([wu / w, wv / w]);
                        [r[0] * w, r[1] * w, w]
                    })
                    .collect();
                let mirrored_nc = NurbsCurve2d::new(nc.degree(), nc.knots().to_vec(), ctrl)
                    .map_err(|e| SketchError::DegenerateGeometry(e.to_string()))?;
                SketchSegmentKind::Nurbs(mirrored_nc)
            }
            SketchSegmentKind::Ellipse {
                center,
                major_end,
                minor_radius,
            } => SketchSegmentKind::Ellipse {
                center: reflect(*center),
                major_end: reflect(*major_end),
                minor_radius: *minor_radius,
            },
            SketchSegmentKind::Slot {
                center_a,
                center_b,
                radius,
            } => SketchSegmentKind::Slot {
                center_a: reflect(*center_a),
                center_b: reflect(*center_b),
                radius: *radius,
            },
            SketchSegmentKind::Polygon {
                center,
                radius,
                sides,
                rotation,
            } => {
                let c_ref = reflect(*center);
                let (s, c) = rotation.sin_cos();
                let v0_ref = reflect([center[0] + radius * c, center[1] + radius * s]);
                let new_rot = (v0_ref[1] - c_ref[1]).atan2(v0_ref[0] - c_ref[0]);
                SketchSegmentKind::Polygon {
                    center: c_ref,
                    radius: *radius,
                    sides: *sides,
                    rotation: new_rot,
                }
            }
        };

        let new_id = sketch.add_segment(mirrored_kind, false, orig_seg.is_construction)?;
        if add_symmetry {
            match orig_seg.kind {
                SketchSegmentKind::Line { .. } | SketchSegmentKind::Nurbs(_) => {
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentStart(orig_id),
                        PointHandle::SegmentStart(new_id),
                        axis_seg,
                    ))?;
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentEnd(orig_id),
                        PointHandle::SegmentEnd(new_id),
                        axis_seg,
                    ))?;
                }
                SketchSegmentKind::Arc { .. } => {
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentStart(orig_id),
                        PointHandle::SegmentStart(new_id),
                        axis_seg,
                    ))?;
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentEnd(orig_id),
                        PointHandle::SegmentEnd(new_id),
                        axis_seg,
                    ))?;
                    sketch.add_constraint(SketchConstraint::EqualRadius(orig_id, new_id))?;
                }
                SketchSegmentKind::Circle { .. } => {
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentCenter(orig_id),
                        PointHandle::SegmentCenter(new_id),
                        axis_seg,
                    ))?;
                    sketch.add_constraint(SketchConstraint::EqualRadius(orig_id, new_id))?;
                }
                SketchSegmentKind::Ellipse { .. }
                | SketchSegmentKind::Slot { .. }
                | SketchSegmentKind::Polygon { .. } => {
                    sketch.add_constraint(SketchConstraint::Symmetric(
                        PointHandle::SegmentCenter(orig_id),
                        PointHandle::SegmentCenter(new_id),
                        axis_seg,
                    ))?;
                }
            }
        }
        created.push(new_id);
    }

    sketch.mark_dirty();
    Ok(created)
}

fn interior_sorted_params(raw: &[f64], tol: f64) -> Vec<f64> {
    let mut pts: Vec<f64> = raw
        .iter()
        .copied()
        .filter(|&t| t.is_finite() && t > tol && t < 1.0 - tol)
        .collect();
    pts.sort_by(f64::total_cmp);
    dedup_sorted_params(pts, tol)
}

fn pick_trim_interval(interior: &[f64], t_pick: f64) -> (f64, f64) {
    let n = interior.len();
    for i in 0..=n {
        let lo = if i == 0 { 0.0 } else { interior[i - 1] };
        let hi = if i == n { 1.0 } else { interior[i] };
        if t_pick >= lo && t_pick <= hi {
            return (lo, hi);
        }
    }
    (interior.last().copied().unwrap_or(0.0), 1.0)
}

fn nearest_arc_param(pick_uv: [f64; 2], center: [f64; 2], start_angle: f64, sweep: f64) -> f64 {
    let ang = (pick_uv[1] - center[1]).atan2(pick_uv[0] - center[0]);
    let abs_sw = sweep.abs();
    let delta = if sweep >= 0.0 {
        (ang - start_angle).rem_euclid(TAU)
    } else {
        (start_angle - ang).rem_euclid(TAU)
    };
    if delta <= abs_sw {
        (delta / abs_sw).clamp(0.0, 1.0)
    } else if TAU - delta < delta - abs_sw {
        0.0
    } else {
        1.0
    }
}

fn ray_segment_hits(
    origin: [f64; 2],
    dir: [f64; 2],
    other: &SketchSegmentKind,
) -> Result<Vec<f64>, SketchError> {
    match other {
        SketchSegmentKind::Line { start, end } => {
            let bx = end[0] - start[0];
            let by = end[1] - start[1];
            let lb = bx.hypot(by);
            if lb <= DEGEN_LEN_TOL {
                return Ok(Vec::new());
            }
            let denom = dir[0] * by - dir[1] * bx;
            if denom.abs() <= 1e-12 * lb {
                return Ok(Vec::new());
            }
            let rx = start[0] - origin[0];
            let ry = start[1] - origin[1];
            let s = (rx * by - ry * bx) / denom;
            let tb = (rx * dir[1] - ry * dir[0]) / denom;
            let eps = SNAP_TOL / lb;
            if s > 1e-7 && tb >= -eps && tb <= 1.0 + eps {
                Ok(vec![s])
            } else {
                Ok(Vec::new())
            }
        }
        SketchSegmentKind::Circle { center, radius } => {
            Ok(ray_circle_hits(origin, dir, *center, *radius, None))
        }
        SketchSegmentKind::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => Ok(ray_circle_hits(
            origin,
            dir,
            *center,
            *radius,
            Some((*start_angle, *sweep)),
        )),
        SketchSegmentKind::Nurbs(_)
        | SketchSegmentKind::Ellipse { .. }
        | SketchSegmentKind::Slot { .. }
        | SketchSegmentKind::Polygon { .. } => Ok(Vec::new()),
    }
}

fn ray_circle_hits(
    origin: [f64; 2],
    dir: [f64; 2],
    center: [f64; 2],
    radius: f64,
    arc: Option<(f64, f64)>,
) -> Vec<f64> {
    let mx = origin[0] - center[0];
    let my = origin[1] - center[1];
    let b = mx * dir[0] + my * dir[1];
    let c = mx * mx + my * my - radius * radius;
    let disc = b * b - c;
    if disc < -2.0 * SNAP_TOL * radius.max(1.0) {
        return Vec::new();
    }
    let sd = disc.max(0.0).sqrt();
    let mut out = Vec::new();
    for s in [-b - sd, -b + sd] {
        if s > 1e-7 {
            let pt = [origin[0] + s * dir[0], origin[1] + s * dir[1]];
            if point_on_circle_arc_param(pt, center, radius, arc).is_some() {
                out.push(s);
            }
        }
    }
    out
}

fn intersect_infinite_lines(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Option<[f64; 2]> {
    let dax = a1[0] - a0[0];
    let day = a1[1] - a0[1];
    let dbx = b1[0] - b0[0];
    let dby = b1[1] - b0[1];
    let la = dax.hypot(day);
    let lb = dbx.hypot(dby);
    let denom = dax * dby - day * dbx;
    if denom.abs() <= 1e-9 * la * lb {
        return None;
    }
    let rx = b0[0] - a0[0];
    let ry = b0[1] - a0[1];
    let ta = (rx * dby - ry * dbx) / denom;
    Some([a0[0] + ta * dax, a0[1] + ta * day])
}

struct CornerResolution {
    corner: [f64; 2],
    a_at_end: bool,
    other_a: [f64; 2],
    b_at_end: bool,
    other_b: [f64; 2],
}

fn resolve_corner_lines(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Result<CornerResolution, SketchError> {
    let pairs = [
        (a1, true, a0, b0, false, b1),
        (a1, true, a0, b1, true, b0),
        (a0, false, a1, b0, false, b1),
        (a0, false, a1, b1, true, b0),
    ];
    for (pa, a_at_end, other_a, pb, b_at_end, other_b) in pairs {
        if dist2(pa, pb) <= 1e-6 {
            let corner = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
            return Ok(CornerResolution {
                corner,
                a_at_end,
                other_a,
                b_at_end,
                other_b,
            });
        }
    }
    let corner = intersect_infinite_lines(a0, a1, b0, b1).ok_or_else(|| {
        SketchError::DegenerateGeometry("fillet lines are parallel or do not meet".to_string())
    })?;
    let a_at_end = dist2(a1, corner) <= dist2(a0, corner);
    let other_a = if a_at_end { a0 } else { a1 };
    let b_at_end = dist2(b1, corner) <= dist2(b0, corner);
    let other_b = if b_at_end { b0 } else { b1 };
    Ok(CornerResolution {
        corner,
        a_at_end,
        other_a,
        b_at_end,
        other_b,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use cadr::constraints::ConstraintStatus;
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::{extend_segment, fillet_corner, mirror_entities, offset_segments, trim_segment};
    use crate::error::SketchError;
    use crate::geometry::{Sketch2d, SketchSegmentKind, dist2};
    use crate::profile::extract_profiles;
    use crate::solver::{SketchSolverConfig, solve_sketch};

    #[test]
    fn trim_and_extend_line_segments() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let h = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let v = sk.add_line([4.0, -3.0], [4.0, 5.0], false, false)?;

        // Trim top tail of vertical line above y = 0.
        trim_segment(&mut sk, v, [4.0, 3.0])?;
        let SketchSegmentKind::Line { start, end } = sk.get_segment(v)?.kind else {
            return Err(SketchError::InvalidOperation("expected line".to_string()));
        };
        assert!(dist2(start, [4.0, -3.0]) < 1e-9);
        assert!(dist2(end, [4.0, 0.0]) < 1e-9);

        // Trim right half of horizontal line at [8, 0] and then extend back to a boundary.
        let right_wall = sk.add_line([10.0, -5.0], [10.0, 5.0], false, false)?;
        let _ = right_wall;
        trim_segment(&mut sk, h, [8.0, 0.0])?;
        let SketchSegmentKind::Line { end: h_end, .. } = sk.get_segment(h)?.kind else {
            return Err(SketchError::InvalidOperation("expected line".to_string()));
        };
        assert!(dist2(h_end, [4.0, 0.0]) < 1e-9);

        extend_segment(&mut sk, h, true)?;
        let SketchSegmentKind::Line { end: h_ext_end, .. } = sk.get_segment(h)?.kind else {
            return Err(SketchError::InvalidOperation("expected line".to_string()));
        };
        assert!(dist2(h_ext_end, [10.0, 0.0]) < 1e-9);
        Ok(())
    }

    #[test]
    fn offset_closed_rectangle_outward_and_inward() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let s0 = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let s1 = sk.add_line([10.0, 0.0], [10.0, 6.0], false, false)?;
        let s2 = sk.add_line([10.0, 6.0], [0.0, 6.0], false, false)?;
        let s3 = sk.add_line([0.0, 6.0], [0.0, 0.0], false, false)?;

        let outer_ids = offset_segments(&mut sk, &[s0, s1, s2, s3], 1.0)?;
        assert_eq!(outer_ids.len(), 4);
        let SketchSegmentKind::Line { start, end } = sk.get_segment(outer_ids[0])?.kind else {
            return Err(SketchError::InvalidOperation("expected line".to_string()));
        };
        assert!(dist2(start, [-1.0, -1.0]) < 1e-9);
        assert!(dist2(end, [11.0, -1.0]) < 1e-9);

        let inner_ids = offset_segments(&mut sk, &[s0, s1, s2, s3], -1.0)?;
        let SketchSegmentKind::Line {
            start: in_s,
            end: in_e,
        } = sk.get_segment(inner_ids[0])?.kind
        else {
            return Err(SketchError::InvalidOperation("expected line".to_string()));
        };
        assert!(dist2(in_s, [1.0, 1.0]) < 1e-9);
        assert!(dist2(in_e, [9.0, 1.0]) < 1e-9);
        Ok(())
    }

    #[test]
    fn fillet_corner_produces_exact_tangent_arc_and_closed_profile() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let s0 = sk.add_line([0.0, 0.0], [10.0, 0.0], false, false)?;
        let s1 = sk.add_line([10.0, 0.0], [10.0, 6.0], false, false)?;
        let _s2 = sk.add_line([10.0, 6.0], [0.0, 6.0], false, false)?;
        let _s3 = sk.add_line([0.0, 6.0], [0.0, 0.0], false, false)?;

        let arc_id = fillet_corner(&mut sk, s0, s1, 2.0)?;
        let SketchSegmentKind::Arc {
            center,
            radius,
            sweep,
            ..
        } = sk.get_segment(arc_id)?.kind
        else {
            return Err(SketchError::InvalidOperation(
                "expected fillet arc".to_string(),
            ));
        };
        assert!(dist2(center, [8.0, 2.0]) < 1e-9);
        assert!((radius - 2.0).abs() < 1e-9);
        assert!((sweep - 0.5 * PI).abs() < 1e-9);
        assert!(dist2(sk.get_segment(s0)?.kind.end_point()?, [8.0, 0.0]) < 1e-9);
        assert!(dist2(sk.get_segment(s1)?.kind.start_point()?, [10.0, 2.0]) < 1e-9);

        let profiles = extract_profiles(&sk)?;
        assert_eq!(profiles.len(), 1);
        let expected_area = 60.0 - (4.0 - PI);
        assert!((profiles[0].area - expected_area).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn mirror_entities_with_symmetry_constraints_solves_after_edit() -> Result<(), SketchError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let mut sk = Sketch2d::xy();
        let axis = sk.add_line([0.0, -5.0], [0.0, 10.0], true, true)?;
        let seg = sk.add_line([2.0, 1.0], [4.0, 3.0], false, false)?;
        let mirrored = mirror_entities(&mut sk, &[seg], axis, true)?;
        assert_eq!(mirrored.len(), 1);
        let m_id = mirrored[0];

        assert!(dist2(sk.get_segment(m_id)?.kind.start_point()?, [-2.0, 1.0]) < 1e-9);
        assert!(dist2(sk.get_segment(m_id)?.kind.end_point()?, [-4.0, 3.0]) < 1e-9);

        // Fix source segment at shifted coordinates and re-solve mirrored counterpart.
        sk.set_segment_kind(
            seg,
            SketchSegmentKind::Line {
                start: [5.0, 2.0],
                end: [7.0, 6.0],
            },
        )?;
        sk.set_segment_fixed(seg, true)?;

        let rep = solve_sketch::<CpuRuntime>(
            &mut sk,
            &client,
            DType::F64,
            &SketchSolverConfig::default(),
        )?;
        assert_eq!(rep.status, ConstraintStatus::WellConstrained);
        assert!(dist2(sk.get_segment(m_id)?.kind.start_point()?, [-5.0, 2.0]) < 1e-8);
        assert!(dist2(sk.get_segment(m_id)?.kind.end_point()?, [-7.0, 6.0]) < 1e-8);
        Ok(())
    }

    #[test]
    fn offset_segments_supports_slot_and_polygon_and_rejects_ellipse() -> Result<(), SketchError> {
        let mut sk = Sketch2d::xy();
        let slot = sk.add_slot([0.0, 0.0], [8.0, 0.0], 2.0, false, false)?;
        let poly = sk.add_polygon([0.0, 10.0], 4.0, 6, 0.0, false, false)?;
        let out = offset_segments(&mut sk, &[slot, poly], 1.5)?;
        assert_eq!(out.len(), 2);

        match sk.get_segment(out[0])?.kind {
            SketchSegmentKind::Slot { radius, .. } => assert!((radius - 3.5).abs() < 1e-9),
            _ => return Err(SketchError::InvalidOperation("expected slot".to_owned())),
        }
        match sk.get_segment(out[1])?.kind {
            SketchSegmentKind::Polygon { radius, sides, .. } => {
                assert_eq!(sides, 6);
                let cos_half = (PI / 6.0).cos();
                let expected_r = 4.0 + 1.5 / cos_half;
                assert!((radius - expected_r).abs() < 1e-9);
                assert!((radius * cos_half - 4.0 * cos_half - 1.5).abs() < 1e-9);
            }
            _ => return Err(SketchError::InvalidOperation("expected polygon".to_owned())),
        }

        let ell = sk.add_ellipse([0.0, 0.0], [5.0, 0.0], 2.5, false, false)?;
        let err = offset_segments(&mut sk, &[ell], 0.5);
        assert!(matches!(err, Err(SketchError::InvalidOperation(_))));
        Ok(())
    }
}
