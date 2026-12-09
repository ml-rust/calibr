//! Exact cylindrical tool-assembly (flute, shank, and holder) collision detection for 3-axis,
//! 3+2 indexed, and 5-axis toolpaths against tessellated target surfaces.

use serde::{Deserialize, Serialize};

use crate::error::{
    CamError, add3, check_non_negative, check_vec3_finite, cross3, dot3, norm3, scale3, sub3,
};
use crate::indexed::{IndexedOperation, build_indexed_world_operations};
use crate::toolpath::{
    MachiningPlane, ToolMove, ToolpathOperation, TriangleSurface, arc_sweep_rad,
};

/// Default assumed CNC tool holder body length above the tool stickout gauge line (in millimeters).
pub const DEFAULT_HOLDER_LENGTH_MM: f64 = 50.0;

/// Summary of tool-assembly collision checks against a target part surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CollisionReport {
    /// Number of moves where the non-cutting shank collided with the target surface.
    pub shank_collision_count: usize,
    /// Number of moves where the tool holder body collided with the target surface.
    pub holder_collision_count: usize,
    /// Number of rapid (`G00`) moves where the cutting flute collided with the target surface.
    pub rapid_collision_count: usize,
    /// Minimum signed radial/3D clearance in millimeters across all checked assembly segments
    /// (`< -tol_mm` indicates penetration).
    pub min_clearance_mm: f64,
    /// `true` when zero flute-rapid, shank, or holder collisions exceeded `tol_mm`.
    pub passed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    Flute,
    Shank,
    Holder,
}

#[derive(Debug, Clone, Copy)]
struct CylSegment {
    kind: SegmentKind,
    h_min: f64,
    h_max: f64,
    radius: f64,
}

#[derive(Debug, Clone, Copy)]
struct TriRecord {
    verts: [[f64; 3]; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
}

#[derive(Default)]
struct MoveHits {
    rapid: bool,
    shank: bool,
    holder: bool,
}

impl MoveHits {
    fn record(&mut self, kind: SegmentKind) {
        match kind {
            SegmentKind::Flute => self.rapid = true,
            SegmentKind::Shank => self.shank = true,
            SegmentKind::Holder => self.holder = true,
        }
    }
}

/// Checks a 3-axis or 5-axis [`ToolpathOperation`] for collisions of the cutting flute (on rapid
/// positioning moves only), non-cutting shank, and tool holder against `target_mesh`.
pub fn check_toolpath_collisions(
    op: &ToolpathOperation,
    target_mesh: &TriangleSurface,
    tol_mm: f64,
) -> Result<CollisionReport, CamError> {
    op.validate()?;
    check_non_negative(tol_mm, "collision.tol_mm")?;
    if op.plane != MachiningPlane::Xy {
        return Err(CamError::InvalidParameter(
            "collision checking supports G17 XY milling/drilling toolpaths".to_string(),
        ));
    }

    let tris = build_tri_records(target_mesh)?;
    let tool = &op.tool;
    let flute_r = tool.radius_mm();
    let shank_r = 0.5 * tool.shank_diameter_mm;
    let holder_r = 0.5 * tool.holder_diameter_mm;
    let r_min = flute_r.min(shank_r).min(holder_r);
    let step = (0.25 * r_min).max(1.0e-3);

    let flute_seg = CylSegment {
        kind: SegmentKind::Flute,
        h_min: 0.0,
        h_max: tool.flute_length_mm,
        radius: flute_r,
    };
    let shank_seg = (tool.stickout_mm > tool.flute_length_mm + 1.0e-9).then_some(CylSegment {
        kind: SegmentKind::Shank,
        h_min: tool.flute_length_mm,
        h_max: tool.stickout_mm,
        radius: shank_r,
    });
    let holder_seg = CylSegment {
        kind: SegmentKind::Holder,
        h_min: tool.stickout_mm,
        h_max: tool.stickout_mm + DEFAULT_HOLDER_LENGTH_MM,
        radius: holder_r,
    };

    let mut cut_segments = Vec::with_capacity(2);
    if let Some(s) = shank_seg {
        cut_segments.push(s);
    }
    cut_segments.push(holder_seg);

    let mut rapid_segments = Vec::with_capacity(3);
    rapid_segments.push(flute_seg);
    if let Some(s) = shank_seg {
        rapid_segments.push(s);
    }
    rapid_segments.push(holder_seg);

    let max_h = tool.stickout_mm + DEFAULT_HOLDER_LENGTH_MM;
    let max_r = flute_r.max(shank_r).max(holder_r);

    let mut shank_collision_count = 0_usize;
    let mut holder_collision_count = 0_usize;
    let mut rapid_collision_count = 0_usize;
    let mut min_clearance = f64::INFINITY;

    let mut prev_pos: Option<[f64; 3]> = None;
    let mut prev_axis: Option<[f64; 3]> = None;
    let mut cand_tris = Vec::with_capacity(tris.len());

    for mv in &op.moves {
        let mut hits = MoveHits::default();

        match *mv {
            ToolMove::Rapid { target, axis } => {
                let is_axial_retract = match (prev_pos, prev_axis) {
                    (Some(p0), Some(a0)) => is_axial_retract_move(p0, target, a0, axis),
                    _ => false,
                };
                let segs = if is_axial_retract {
                    &cut_segments
                } else {
                    &rapid_segments
                };
                let start = prev_pos.unwrap_or(target);
                let start_axis = prev_axis.unwrap_or(axis);
                check_linear_motion(
                    start,
                    target,
                    start_axis,
                    axis,
                    segs,
                    max_h,
                    max_r,
                    step,
                    tol_mm,
                    &tris,
                    &mut cand_tris,
                    &mut min_clearance,
                    &mut hits,
                );
                prev_pos = Some(target);
                prev_axis = Some(axis);
            }
            ToolMove::Linear { target, axis, .. } => {
                let start = prev_pos.unwrap_or(target);
                let start_axis = prev_axis.unwrap_or(axis);
                check_linear_motion(
                    start,
                    target,
                    start_axis,
                    axis,
                    &cut_segments,
                    max_h,
                    max_r,
                    step,
                    tol_mm,
                    &tris,
                    &mut cand_tris,
                    &mut min_clearance,
                    &mut hits,
                );
                prev_pos = Some(target);
                prev_axis = Some(axis);
            }
            ToolMove::ArcCw {
                target,
                center_offset,
                axis,
                ..
            }
            | ToolMove::ArcCcw {
                target,
                center_offset,
                axis,
                ..
            } => {
                let clockwise = matches!(mv, ToolMove::ArcCw { .. });
                let start = prev_pos.unwrap_or(target);
                let start_axis = prev_axis.unwrap_or(axis);
                let (radius, a0, sweep, center) = arc_sweep_rad(
                    [start[0], start[1]],
                    [target[0], target[1]],
                    center_offset,
                    clockwise,
                );
                let arc_len = (radius * sweep).hypot(target[2] - start[2]);
                let seg_count = ((arc_len / step).ceil() as usize).max(4);
                let sign = if clockwise { -1.0 } else { 1.0 };

                let mut p_cur = start;
                let mut a_cur = start_axis;
                for i in 1..=seg_count {
                    let t = i as f64 / seg_count as f64;
                    let ang = a0 + sign * sweep * t;
                    let p_next = if i == seg_count {
                        target
                    } else {
                        [
                            center[0] + radius * ang.cos(),
                            center[1] + radius * ang.sin(),
                            start[2] + (target[2] - start[2]) * t,
                        ]
                    };
                    let a_next = interp_unit_axis(start_axis, axis, t);
                    check_linear_motion(
                        p_cur,
                        p_next,
                        a_cur,
                        a_next,
                        &cut_segments,
                        max_h,
                        max_r,
                        step,
                        tol_mm,
                        &tris,
                        &mut cand_tris,
                        &mut min_clearance,
                        &mut hits,
                    );
                    p_cur = p_next;
                    a_cur = a_next;
                }
                prev_pos = Some(target);
                prev_axis = Some(axis);
            }
            ToolMove::DrillCycle {
                x,
                y,
                z_bottom,
                retract_z,
                axis,
                ..
            } => {
                let retract_pt = [x, y, retract_z];
                let bottom_pt = add3(retract_pt, scale3(axis, z_bottom - retract_z));

                // Check rapid positioning to R-plane when moving down or laterally from prior pos.
                if let Some(p0) = prev_pos {
                    let a0 = prev_axis.unwrap_or(axis);
                    if norm3(sub3(retract_pt, p0)) > 1.0e-9 {
                        let approach_segs = if is_axial_retract_move(p0, retract_pt, a0, axis) {
                            &cut_segments
                        } else {
                            &rapid_segments
                        };
                        check_linear_motion(
                            p0,
                            retract_pt,
                            a0,
                            axis,
                            approach_segs,
                            max_h,
                            max_r,
                            step,
                            tol_mm,
                            &tris,
                            &mut cand_tris,
                            &mut min_clearance,
                            &mut hits,
                        );
                    }
                }

                // Check cutting plunge from retract_pt to bottom_pt (shank + holder only).
                check_linear_motion(
                    retract_pt,
                    bottom_pt,
                    axis,
                    axis,
                    &cut_segments,
                    max_h,
                    max_r,
                    step,
                    tol_mm,
                    &tris,
                    &mut cand_tris,
                    &mut min_clearance,
                    &mut hits,
                );

                prev_pos = Some(retract_pt);
                prev_axis = Some(axis);
            }
        }

        if hits.rapid {
            rapid_collision_count += 1;
        }
        if hits.shank {
            shank_collision_count += 1;
        }
        if hits.holder {
            holder_collision_count += 1;
        }
    }

    let passed =
        shank_collision_count == 0 && holder_collision_count == 0 && rapid_collision_count == 0;
    Ok(CollisionReport {
        shank_collision_count,
        holder_collision_count,
        rapid_collision_count,
        min_clearance_mm: min_clearance,
        passed,
    })
}

/// Converts a sequence of 3+2 [`IndexedOperation`]s into world coordinates with clearance-sphere
/// retract transitions via [`build_indexed_world_operations`] and runs
/// [`check_toolpath_collisions`] across all resulting world operations.
pub fn check_indexed_collisions(
    ops: &[IndexedOperation],
    sphere_center_mm: [f64; 3],
    target_mesh: &TriangleSurface,
    tol_mm: f64,
) -> Result<CollisionReport, CamError> {
    let world_ops = build_indexed_world_operations(ops, sphere_center_mm)?;
    let mut shank_collision_count = 0_usize;
    let mut holder_collision_count = 0_usize;
    let mut rapid_collision_count = 0_usize;
    let mut min_clearance_mm = f64::INFINITY;

    for wop in &world_ops {
        let report = check_toolpath_collisions(wop, target_mesh, tol_mm)?;
        shank_collision_count += report.shank_collision_count;
        holder_collision_count += report.holder_collision_count;
        rapid_collision_count += report.rapid_collision_count;
        min_clearance_mm = min_clearance_mm.min(report.min_clearance_mm);
    }

    let passed =
        shank_collision_count == 0 && holder_collision_count == 0 && rapid_collision_count == 0;
    Ok(CollisionReport {
        shank_collision_count,
        holder_collision_count,
        rapid_collision_count,
        min_clearance_mm,
        passed,
    })
}

fn build_tri_records(mesh: &TriangleSurface) -> Result<Vec<TriRecord>, CamError> {
    if mesh.positions.is_empty() || mesh.triangles.is_empty() {
        return Err(CamError::InvalidGeometry(
            "target mesh must be non-empty for collision checking".to_string(),
        ));
    }
    for &p in &mesh.positions {
        check_vec3_finite(p, "surface.position")?;
    }
    let n = mesh.positions.len();
    let mut out = Vec::with_capacity(mesh.triangles.len());
    for &tri in &mesh.triangles {
        if tri[0] >= n || tri[1] >= n || tri[2] >= n {
            return Err(CamError::InvalidGeometry(format!(
                "triangle index {tri:?} out of bounds for {n} vertices"
            )));
        }
        let v0 = mesh.positions[tri[0]];
        let v1 = mesh.positions[tri[1]];
        let v2 = mesh.positions[tri[2]];
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for v in [v0, v1, v2] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }
        out.push(TriRecord {
            verts: [v0, v1, v2],
            bmin,
            bmax,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn check_linear_motion(
    start: [f64; 3],
    end: [f64; 3],
    start_axis: [f64; 3],
    end_axis: [f64; 3],
    segments: &[CylSegment],
    max_h: f64,
    max_r: f64,
    step: f64,
    tol_mm: f64,
    tris: &[TriRecord],
    cand_tris: &mut Vec<TriRecord>,
    min_clearance: &mut f64,
    hits: &mut MoveHits,
) {
    let delta = sub3(end, start);
    let axis_diff = norm3(sub3(end_axis, start_axis));
    let axis_constant = axis_diff <= 1.0e-9;
    let dp_z = dot3(delta, end_axis);

    let (move_bmin, move_bmax) = swept_move_aabb(start, end, start_axis, end_axis, max_h, max_r);
    cand_tris.clear();
    let prune_bound = if min_clearance.is_finite() {
        min_clearance.max(0.0)
    } else {
        f64::INFINITY
    };
    for &tri in tris {
        if prune_bound.is_finite()
            && aabb_dist(tri.bmin, tri.bmax, move_bmin, move_bmax) > prune_bound + 1.0e-6
        {
            continue;
        }
        cand_tris.push(tri);
    }

    // Exact constant-Z swept segment check when tool axis is constant and dP . axis == 0.
    if axis_constant && dp_z.abs() <= 1.0e-9 {
        let (u_ax, v_ax) = ortho_basis(end_axis);
        let end_uv = [dot3(delta, u_ax), dot3(delta, v_ax)];
        for &tri in cand_tris.iter() {
            let v_local = [
                to_local_frame(tri.verts[0], start, u_ax, v_ax, end_axis),
                to_local_frame(tri.verts[1], start, u_ax, v_ax, end_axis),
                to_local_frame(tri.verts[2], start, u_ax, v_ax, end_axis),
            ];
            for &seg in segments {
                let c = swept_cyl_tri_clearance_local(v_local, end_uv, seg);
                if c < *min_clearance {
                    *min_clearance = c;
                }
                if c < -tol_mm {
                    hits.record(seg.kind);
                }
            }
        }
        return;
    }

    // General dense sampling along path and axis orientation when dP_z != 0 or axis rotates.
    let dist = norm3(delta);
    let rot_arc = axis_diff * max_h;
    let path_len = dist.max(rot_arc);
    let samples = if path_len <= 1.0e-12 {
        0_usize
    } else {
        ((path_len / step).ceil() as usize).max(1)
    };

    for i in 0..=samples {
        let t = if samples == 0 {
            0.0
        } else {
            i as f64 / samples as f64
        };
        let pos = add3(start, scale3(delta, t));
        let axis = interp_unit_axis(start_axis, end_axis, t);
        let (u_ax, v_ax) = ortho_basis(axis);
        let (pose_bmin, pose_bmax) = pose_aabb(pos, axis, max_h, max_r);
        let pose_prune = if min_clearance.is_finite() {
            min_clearance.max(0.0)
        } else {
            f64::INFINITY
        };

        for &tri in cand_tris.iter() {
            if pose_prune.is_finite()
                && aabb_dist(tri.bmin, tri.bmax, pose_bmin, pose_bmax) > pose_prune + 1.0e-6
            {
                continue;
            }
            let v_local = [
                to_local_frame(tri.verts[0], pos, u_ax, v_ax, axis),
                to_local_frame(tri.verts[1], pos, u_ax, v_ax, axis),
                to_local_frame(tri.verts[2], pos, u_ax, v_ax, axis),
            ];
            for &seg in segments {
                let c = cyl_tri_clearance_local(v_local, seg);
                if c < *min_clearance {
                    *min_clearance = c;
                }
                if c < -tol_mm {
                    hits.record(seg.kind);
                }
            }
        }
    }
}

fn is_axial_retract_move(p0: [f64; 3], target: [f64; 3], a0: [f64; 3], axis: [f64; 3]) -> bool {
    let delta = sub3(target, p0);
    let proj = dot3(delta, axis);
    let perp = sub3(delta, scale3(axis, proj));
    norm3(perp) <= 1.0e-6 && proj > 1.0e-9 && dot3(delta, a0) > 0.0
}

fn cyl_tri_clearance_local(v_local: [[f64; 3]; 3], seg: CylSegment) -> f64 {
    cyl_or_swept_tri_clearance_local(v_local, None, seg)
}

fn swept_cyl_tri_clearance_local(v_local: [[f64; 3]; 3], end_uv: [f64; 2], seg: CylSegment) -> f64 {
    cyl_or_swept_tri_clearance_local(v_local, Some(end_uv), seg)
}

fn cyl_or_swept_tri_clearance_local(
    v_local: [[f64; 3]; 3],
    end_uv: Option<[f64; 2]>,
    seg: CylSegment,
) -> f64 {
    let dist_2d = |poly: &[[f64; 2]]| match end_uv {
        Some(b) => segment_to_convex_polygon_dist_2d([0.0, 0.0], b, poly),
        None => point_to_convex_polygon_dist_2d([0.0, 0.0], poly),
    };

    let tri_h_min = v_local[0][2].min(v_local[1][2]).min(v_local[2][2]);
    let tri_h_max = v_local[0][2].max(v_local[1][2]).max(v_local[2][2]);

    if tri_h_max <= seg.h_min + 1.0e-9 || tri_h_min >= seg.h_max - 1.0e-9 {
        let axial_gap = if tri_h_max <= seg.h_min + 1.0e-9 {
            (seg.h_min - tri_h_max).max(0.0)
        } else {
            (tri_h_min - seg.h_max).max(0.0)
        };
        let tri_2d = [
            [v_local[0][0], v_local[0][1]],
            [v_local[1][0], v_local[1][1]],
            [v_local[2][0], v_local[2][1]],
        ];
        let radial_gap = (dist_2d(&tri_2d) - seg.radius).max(0.0);
        return radial_gap.hypot(axial_gap);
    }

    let clipped = clip_tri_to_slab(&v_local, seg.h_min, seg.h_max);
    if clipped.is_empty() {
        return f64::INFINITY;
    }
    dist_2d(&clipped) - seg.radius
}

fn clip_tri_to_slab(tri: &[[f64; 3]; 3], h_min: f64, h_max: f64) -> Vec<[f64; 2]> {
    let above = clip_poly_halfspace_h(tri, h_min, true);
    let inside = clip_poly_halfspace_h(&above, h_max, false);
    inside.into_iter().map(|p| [p[0], p[1]]).collect()
}

fn clip_poly_halfspace_h(poly: &[[f64; 3]], bound: f64, keep_above: bool) -> Vec<[f64; 3]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let is_inside = |h: f64| -> bool { if keep_above { h >= bound } else { h <= bound } };
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = is_inside(a[2]);
        let b_in = is_inside(b[2]);
        if a_in && b_in {
            out.push(b);
        } else if a_in && !b_in {
            out.push(intersect_h_plane(a, b, bound));
        } else if !a_in && b_in {
            out.push(intersect_h_plane(a, b, bound));
            out.push(b);
        }
    }
    out
}

fn intersect_h_plane(a: [f64; 3], b: [f64; 3], bound: f64) -> [f64; 3] {
    let dh = b[2] - a[2];
    let t = if dh.abs() > 1.0e-15 {
        ((bound - a[2]) / dh).clamp(0.0, 1.0)
    } else {
        0.5
    };
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), bound]
}

fn point_to_convex_polygon_dist_2d(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    match poly.len() {
        0 => return f64::INFINITY,
        1 => return (p[0] - poly[0][0]).hypot(p[1] - poly[0][1]),
        2 => return point_to_segment_dist_2d(p, poly[0], poly[1]),
        _ => {}
    }

    if point_in_convex_polygon_2d(p, poly) {
        return 0.0;
    }

    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let d = point_to_segment_dist_2d(p, poly[i], poly[(i + 1) % n]);
        best = best.min(d);
    }
    best
}

fn segment_to_convex_polygon_dist_2d(a: [f64; 2], b: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    if (a[0] - b[0]).hypot(a[1] - b[1]) <= 1.0e-12 {
        return point_to_convex_polygon_dist_2d(a, poly);
    }
    match poly.len() {
        0 => return f64::INFINITY,
        1 => return point_to_segment_dist_2d(poly[0], a, b),
        2 => {
            if segments_properly_intersect_2d(a, b, poly[0], poly[1]) {
                return 0.0;
            }
            return point_to_segment_dist_2d(a, poly[0], poly[1])
                .min(point_to_segment_dist_2d(b, poly[0], poly[1]))
                .min(point_to_segment_dist_2d(poly[0], a, b))
                .min(point_to_segment_dist_2d(poly[1], a, b));
        }
        _ => {}
    }

    if point_in_convex_polygon_2d(a, poly) || point_in_convex_polygon_2d(b, poly) {
        return 0.0;
    }

    let n = poly.len();
    for i in 0..n {
        if segments_properly_intersect_2d(a, b, poly[i], poly[(i + 1) % n]) {
            return 0.0;
        }
    }

    let mut best =
        point_to_convex_polygon_dist_2d(a, poly).min(point_to_convex_polygon_dist_2d(b, poly));
    for &v in poly {
        best = best.min(point_to_segment_dist_2d(v, a, b));
    }
    best
}

fn point_in_convex_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut area2 = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() <= 1.0e-12 {
        return false;
    }

    let mut has_pos = false;
    let mut has_neg = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let cross = orient2d(a, b, p);
        if cross > 1.0e-12 {
            has_pos = true;
        } else if cross < -1.0e-12 {
            has_neg = true;
        }
        if has_pos && has_neg {
            return false;
        }
    }
    true
}

fn segments_properly_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_to_segment_dist_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 > 1.0e-15 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - (a[0] + t * abx)).hypot(p[1] - (a[1] + t * aby))
}

fn ortho_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if axis[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let raw_u = cross3(ref_v, axis);
    let u_len = norm3(raw_u);
    let u = if u_len > 1.0e-12 {
        scale3(raw_u, u_len.recip())
    } else {
        [1.0, 0.0, 0.0]
    };
    let v = cross3(axis, u);
    (u, v)
}

fn to_local_frame(
    pt: [f64; 3],
    origin: [f64; 3],
    u_ax: [f64; 3],
    v_ax: [f64; 3],
    w_ax: [f64; 3],
) -> [f64; 3] {
    let rel = sub3(pt, origin);
    [dot3(rel, u_ax), dot3(rel, v_ax), dot3(rel, w_ax)]
}

fn interp_unit_axis(start_axis: [f64; 3], end_axis: [f64; 3], t: f64) -> [f64; 3] {
    let raw = add3(scale3(start_axis, 1.0 - t), scale3(end_axis, t));
    let n = norm3(raw);
    if n > 1.0e-12 {
        scale3(raw, n.recip())
    } else {
        end_axis
    }
}

fn pose_aabb(pos: [f64; 3], axis: [f64; 3], max_h: f64, max_r: f64) -> ([f64; 3], [f64; 3]) {
    let top = add3(pos, scale3(axis, max_h));
    let mut bmin = [0.0_f64; 3];
    let mut bmax = [0.0_f64; 3];
    for k in 0..3 {
        let ext = max_r * (1.0 - axis[k] * axis[k]).max(0.0).sqrt();
        bmin[k] = pos[k].min(top[k]) - ext;
        bmax[k] = pos[k].max(top[k]) + ext;
    }
    (bmin, bmax)
}

fn swept_move_aabb(
    start: [f64; 3],
    end: [f64; 3],
    start_axis: [f64; 3],
    end_axis: [f64; 3],
    max_h: f64,
    max_r: f64,
) -> ([f64; 3], [f64; 3]) {
    if norm3(sub3(end_axis, start_axis)) <= 1.0e-9 {
        let (a_min, a_max) = pose_aabb(start, end_axis, max_h, max_r);
        let (b_min, b_max) = pose_aabb(end, end_axis, max_h, max_r);
        return (
            [
                a_min[0].min(b_min[0]),
                a_min[1].min(b_min[1]),
                a_min[2].min(b_min[2]),
            ],
            [
                a_max[0].max(b_max[0]),
                a_max[1].max(b_max[1]),
                a_max[2].max(b_max[2]),
            ],
        );
    }
    let pad = max_h + max_r;
    (
        [
            start[0].min(end[0]) - pad,
            start[1].min(end[1]) - pad,
            start[2].min(end[2]) - pad,
        ],
        [
            start[0].max(end[0]) + pad,
            start[1].max(end[1]) + pad,
            start[2].max(end[2]) + pad,
        ],
    )
}

fn aabb_dist(a_min: [f64; 3], a_max: [f64; 3], b_min: [f64; 3], b_max: [f64; 3]) -> f64 {
    let mut sq = 0.0_f64;
    for k in 0..3 {
        if a_max[k] < b_min[k] {
            let d = b_min[k] - a_max[k];
            sq += d * d;
        } else if b_max[k] < a_min[k] {
            let d = a_min[k] - b_max[k];
            sq += d * d;
        }
    }
    sq.sqrt()
}
