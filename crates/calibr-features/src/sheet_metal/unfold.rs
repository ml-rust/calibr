//! Sheet-metal unfolding to true-arc `Profile2d` flat patterns and centered bend lines.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, SQRT_2, TAU};

use cadr::brep::{Profile2d, ProfileLoop2d, ProfileSegment2d};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::sheet_metal::flange::{
    BendDirection, EdgeFrame, FlangeEdge, ResolvedFlange, SheetMetalPart, group_flanges_by_edge,
    resolve_part_flanges,
};
use crate::sheet_metal::relief::{ReliefKind, validate_corner_relief};

const JOIN_TOL: f64 = 1e-9;
const EDGE_SNAP_TOL: f64 = 1e-6;

/// Press-brake bend centerline emitted on an unfolded flat blank.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BendLine2d {
    /// Identifier of the corresponding flange on [`SheetMetalPart`].
    pub flange_id: u32,
    /// Start point `[x, y]` of the bend centerline in millimeters.
    pub start: [f64; 2],
    /// End point `[x, y]` of the bend centerline in millimeters.
    pub end: [f64; 2],
    /// Fold direction (`Up` or `Down`) relative to the stationary base tab.
    pub direction: BendDirection,
    /// Bend angle in degrees.
    pub angle_deg: f64,
    /// Inside bend radius in millimeters.
    pub inner_radius_mm: f64,
    /// Bend allowance along the neutral axis in millimeters.
    pub bend_allowance_mm: f64,
    /// Bend deduction relative to outside mold line leg lengths in millimeters.
    pub bend_deduction_mm: f64,
    /// Effective neutral-axis K-factor for this bend.
    pub k_factor: f64,
    /// Deterministic zero-based flange order index.
    pub order: usize,
}

/// Complete unfolded sheet-metal blank with true-arc profile loops and bend annotations.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatPattern {
    /// True-arc 2D cutting profile (`Line` + `Arc` reliefs + exact `Circle` holes).
    pub profile: Profile2d,
    /// Centered bend lines corresponding to each flange.
    pub bend_lines: Vec<BendLine2d>,
    /// Overall flat blank bounding dimensions `[width_mm, height_mm]`.
    pub bounding_rect_mm: [f64; 2],
    /// Exact total perimeter and cutout laser/punch cut length in millimeters.
    pub total_cut_length_mm: f64,
    /// Relief validation warnings collected across all flanges.
    pub relief_warnings: Vec<String>,
}

/// Unfolds `part` into a validated true-arc [`FlatPattern`].
///
/// Each flange extends beyond its bend tangent line (`base_edge - OSSB * out_normal`)
/// by `flange_flat = length_mm - OSSB + BA`, producing exact shop blank dimensions
/// (`base_width + 2 * length - 2 * BD` for opposing 90-degree flanges).
pub fn unfold_sheet_metal(part: &SheetMetalPart) -> Result<FlatPattern, FeatureError> {
    let resolved = resolve_part_flanges(part)?;
    let mut relief_warnings = Vec::new();
    for f in &resolved {
        let val = validate_corner_relief(&f.spec.relief, part.thickness_mm, f.spec.inner_radius_mm);
        for w in val.warnings {
            relief_warnings.push(format!("flange {}: {w}", f.spec.id));
        }
        let flange_flat = f.spec.length_mm - f.bend.outside_setback_mm + f.bend.bend_allowance_mm;
        if !flange_flat.is_finite() || flange_flat <= EDGE_SNAP_TOL {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} unfolded flat extension ({flange_flat:.3}) must be positive",
                f.spec.id
            )));
        }
    }

    let edge_lists = group_flanges_by_edge(&resolved);
    let corner_trims = compute_corner_trims(part, &edge_lists);

    let mut segs: Vec<ProfileSegment2d> = Vec::new();
    let start_corner_pt = initial_perimeter_point(part, &edge_lists, &corner_trims);
    let mut cursor = start_corner_pt;

    for edge_idx in 0..4 {
        let frame = FlangeEdge::ALL_CCW[edge_idx].frame(part.base_width_mm, part.base_depth_mm);
        let prev_corner = (edge_idx + 3) % 4;
        let cur_corner = edge_idx;

        let s_begin = corner_trims[prev_corner].next_start_s;
        let s_finish = frame.length - corner_trims[cur_corner].prev_end_trim;

        let list = &edge_lists[edge_idx];
        let mut s_pos = s_begin;

        for (local_idx, f) in list.iter().enumerate() {
            let touches_prev = local_idx == 0 && f.s_start <= EDGE_SNAP_TOL;
            let touches_next =
                local_idx + 1 == list.len() && f.s_end >= frame.length - EDGE_SNAP_TOL;
            let n_ext = flange_outer_offset(f);

            let seg_a = if touches_prev && corner_trims[prev_corner].both_flanged {
                s_begin
            } else {
                f.s_start.max(s_begin)
            };
            let seg_b = if touches_next && corner_trims[cur_corner].both_flanged {
                s_finish
            } else {
                f.s_end.min(s_finish)
            };
            if seg_b <= seg_a + EDGE_SNAP_TOL {
                continue;
            }

            if !touches_prev && seg_a > s_pos + EDGE_SNAP_TOL {
                push_transition_relief(
                    &mut segs,
                    &mut cursor,
                    &frame,
                    &mut s_pos,
                    seg_a,
                    n_ext,
                    f,
                    true,
                    part,
                )?;
            } else if touches_prev && !corner_trims[prev_corner].both_flanged {
                push_line(&mut segs, &mut cursor, frame.point(0.0, n_ext));
            } else if !touches_prev {
                push_line(&mut segs, &mut cursor, frame.point(seg_a, n_ext));
            }

            push_line(&mut segs, &mut cursor, frame.point(seg_b, n_ext));
            s_pos = seg_b;

            if !touches_next && seg_b < s_finish - EDGE_SNAP_TOL {
                let s_exit_limit = match list.get(local_idx + 1) {
                    Some(nf) => {
                        let next_a = nf.s_start.min(s_finish);
                        if next_a > seg_b + EDGE_SNAP_TOL {
                            0.5 * (seg_b + next_a)
                        } else {
                            seg_b
                        }
                    }
                    None => s_finish,
                };
                if s_exit_limit > seg_b + EDGE_SNAP_TOL {
                    push_transition_relief(
                        &mut segs,
                        &mut cursor,
                        &frame,
                        &mut s_pos,
                        s_exit_limit,
                        n_ext,
                        f,
                        false,
                        part,
                    )?;
                }
            }
        }

        if list.is_empty()
            || (!corner_trims[cur_corner].both_flanged && s_pos < s_finish - EDGE_SNAP_TOL)
        {
            push_line(&mut segs, &mut cursor, frame.point(s_finish, 0.0));
        }

        push_corner_transition(
            &mut segs,
            &mut cursor,
            part,
            edge_idx,
            &edge_lists,
            &corner_trims[cur_corner],
        )?;
    }

    if let Some(first_pt) = segs.first().and_then(|s| s.start_point().ok())
        && dist2(cursor, first_pt) > JOIN_TOL
    {
        push_line(&mut segs, &mut cursor, first_pt);
    }

    let outer = ProfileLoop2d::from_segments(segs)?;
    let mut holes = Vec::with_capacity(part.base_holes.len());
    for &(center, radius) in &part.base_holes {
        holes.push(ProfileLoop2d::circle(center, radius)?);
    }
    let profile = Profile2d::xy(outer, holes)?;

    let bend_lines = build_bend_lines(part, &resolved, &edge_lists, &corner_trims);
    let bounding_rect_mm = compute_outer_bbox_size(&profile.outer)?;

    let mut total_cut_length_mm = 0.0_f64;
    for seg in &profile.outer.segments {
        total_cut_length_mm += seg.length()?;
    }
    for hole in &profile.holes {
        for seg in &hole.segments {
            total_cut_length_mm += seg.length()?;
        }
    }

    Ok(FlatPattern {
        profile,
        bend_lines,
        bounding_rect_mm,
        total_cut_length_mm,
        relief_warnings,
    })
}

#[derive(Debug, Clone, Copy)]
struct CornerTrim {
    both_flanged: bool,
    prev_end_trim: f64,
    next_start_s: f64,
    relief: ReliefKind,
    r_eff: f64,
    s_eff: f64,
    miter_h: f64,
}

#[inline]
fn flange_outer_offset(f: &ResolvedFlange) -> f64 {
    let flange_flat = f.spec.length_mm - f.bend.outside_setback_mm + f.bend.bend_allowance_mm;
    -f.bend.outside_setback_mm + flange_flat
}

fn compute_corner_trims(
    part: &SheetMetalPart,
    edge_lists: &[Vec<&ResolvedFlange>; 4],
) -> [CornerTrim; 4] {
    let mut trims = [CornerTrim {
        both_flanged: false,
        prev_end_trim: 0.0,
        next_start_s: 0.0,
        relief: ReliefKind::Tear,
        r_eff: 0.0,
        s_eff: 0.0,
        miter_h: 0.0,
    }; 4];

    for (edge_idx, slot) in trims.iter_mut().enumerate() {
        let next_idx = (edge_idx + 1) % 4;
        let frame_cur = FlangeEdge::ALL_CCW[edge_idx].frame(part.base_width_mm, part.base_depth_mm);

        let f_out = edge_lists[edge_idx]
            .last()
            .copied()
            .filter(|f| f.s_end >= frame_cur.length - EDGE_SNAP_TOL);
        let f_in = edge_lists[next_idx]
            .first()
            .copied()
            .filter(|f| f.s_start <= EDGE_SNAP_TOL);

        if let (Some(fo), Some(fi)) = (f_out, f_in) {
            let ossb_cur = fo.bend.outside_setback_mm;
            let ossb_next = fi.bend.outside_setback_mm;
            let flat_cur = fo.spec.length_mm - ossb_cur + fo.bend.bend_allowance_mm;
            let flat_next = fi.spec.length_mm - ossb_next + fi.bend.bend_allowance_mm;

            let min_core = (part.base_width_mm - ossb_cur - ossb_next)
                .min(part.base_depth_mm - ossb_cur - ossb_next)
                .max(1.0);
            let max_r = (0.45 * flat_cur.min(flat_next) / SQRT_2)
                .min(0.3 * min_core)
                .max(0.05);
            let max_s = (0.3 * min_core).max(0.05);

            let relief = combine_corner_relief(fo.spec.relief, fi.spec.relief);
            let (dx_trim, dy_trim, r_eff, s_eff, miter_h) = match relief {
                ReliefKind::Tear => (0.0, 0.0, 0.0, 0.0, 0.0),
                ReliefKind::Mitered { gap_mm } => {
                    let h = (0.5 * gap_mm).clamp(0.05, max_s.min(0.4 * flat_cur.min(flat_next)));
                    (h, h, 0.0, 0.0, h)
                }
                ReliefKind::RoundCorner { radius_mm } => {
                    let r = radius_mm.clamp(0.05, max_r);
                    (0.0, 0.0, r, 0.0, 0.0)
                }
                ReliefKind::Obround { width_mm, depth_mm }
                | ReliefKind::Rectangular { width_mm, depth_mm } => {
                    let r = (0.5 * width_mm).clamp(0.05, max_r);
                    let s = (depth_mm - ossb_cur.min(ossb_next)).max(r).min(max_s);
                    (0.0, 0.0, r, s, 0.0)
                }
            };

            *slot = CornerTrim {
                both_flanged: true,
                prev_end_trim: ossb_next + dx_trim,
                next_start_s: ossb_cur + dy_trim,
                relief,
                r_eff,
                s_eff,
                miter_h,
            };
        }
    }

    trims
}

fn combine_corner_relief(a: ReliefKind, b: ReliefKind) -> ReliefKind {
    match (a, b) {
        (ReliefKind::Tear, other) | (other, ReliefKind::Tear) => other,
        _ => a,
    }
}

fn initial_perimeter_point(
    part: &SheetMetalPart,
    edge_lists: &[Vec<&ResolvedFlange>; 4],
    trims: &[CornerTrim; 4],
) -> [f64; 2] {
    let front = FlangeEdge::Front.frame(part.base_width_mm, part.base_depth_mm);
    let left_len = FlangeEdge::Left
        .frame(part.base_width_mm, part.base_depth_mm)
        .length;

    let f_left = edge_lists[3]
        .last()
        .copied()
        .filter(|f| f.s_end >= left_len - EDGE_SNAP_TOL);
    let f_front = edge_lists[0]
        .first()
        .copied()
        .filter(|f| f.s_start <= EDGE_SNAP_TOL);

    match (f_left, f_front) {
        (Some(_), Some(ff)) => front.point(trims[3].next_start_s, flange_outer_offset(ff)),
        (Some(fl), None) => front.point(-flange_outer_offset(fl), 0.0),
        (None, Some(ff)) => front.point(0.0, flange_outer_offset(ff)),
        (None, None) => [0.0, 0.0],
    }
}

fn push_corner_transition(
    segs: &mut Vec<ProfileSegment2d>,
    cursor: &mut [f64; 2],
    part: &SheetMetalPart,
    edge_idx: usize,
    edge_lists: &[Vec<&ResolvedFlange>; 4],
    trim: &CornerTrim,
) -> Result<(), FeatureError> {
    let next_idx = (edge_idx + 1) % 4;
    let frame_cur = FlangeEdge::ALL_CCW[edge_idx].frame(part.base_width_mm, part.base_depth_mm);
    let frame_next = FlangeEdge::ALL_CCW[next_idx].frame(part.base_width_mm, part.base_depth_mm);

    let f_out = edge_lists[edge_idx]
        .last()
        .copied()
        .filter(|f| f.s_end >= frame_cur.length - EDGE_SNAP_TOL);
    let f_in = edge_lists[next_idx]
        .first()
        .copied()
        .filter(|f| f.s_start <= EDGE_SNAP_TOL);

    let (Some(fo), Some(fi)) = (f_out, f_in) else {
        if let (Some(fo), None) = (f_out, f_in) {
            let p_meet = frame_cur.point(frame_cur.length, flange_outer_offset(fo));
            push_line(segs, cursor, p_meet);
        } else if let (None, Some(fi)) = (f_out, f_in) {
            let p_meet = frame_next.point(0.0, flange_outer_offset(fi));
            push_line(segs, cursor, p_meet);
        }
        return Ok(());
    };

    let p_corner = frame_next.origin;
    let u1 = frame_cur.tangent;
    let u2 = frame_next.tangent;
    let ossb_cur = fo.bend.outside_setback_mm;
    let ossb_next = fi.bend.outside_setback_mm;
    let n_ext_next = flange_outer_offset(fi);

    let p_bt = [
        p_corner[0] + ossb_cur * u2[0] - ossb_next * u1[0],
        p_corner[1] + ossb_cur * u2[1] - ossb_next * u1[1],
    ];
    let p_next_outer = [
        p_corner[0] + trim.next_start_s * u2[0] + n_ext_next * u1[0],
        p_corner[1] + trim.next_start_s * u2[1] + n_ext_next * u1[1],
    ];

    match trim.relief {
        ReliefKind::Tear => {
            push_line(segs, cursor, p_bt);
            push_line(segs, cursor, p_next_outer);
        }
        ReliefKind::Mitered { .. } => {
            let h = trim.miter_h;
            let p_m1 = [p_bt[0] - h * u1[0], p_bt[1] - h * u1[1]];
            let p_m2 = [p_bt[0] + h * u2[0], p_bt[1] + h * u2[1]];
            push_line(segs, cursor, p_m1);
            push_line(segs, cursor, p_m2);
            push_line(segs, cursor, p_next_outer);
        }
        ReliefKind::RoundCorner { .. } => {
            let r = trim.r_eff;
            let p_arc_start = [p_bt[0] - r * u2[0], p_bt[1] - r * u2[1]];
            let start_ang = (p_arc_start[1] - p_bt[1]).atan2(p_arc_start[0] - p_bt[0]);
            push_line(segs, cursor, p_arc_start);
            push_arc(segs, cursor, p_bt, r, start_ang, -3.0 * FRAC_PI_2)?;
            push_line(segs, cursor, p_next_outer);
        }
        ReliefKind::Obround { .. } | ReliefKind::Rectangular { .. } => {
            let r = trim.r_eff;
            let s = trim.s_eff;
            let u_diag = [
                (-u1[0] + u2[0]) * FRAC_1_SQRT_2,
                (-u1[1] + u2[1]) * FRAC_1_SQRT_2,
            ];
            let v_perp = [
                (u1[0] + u2[0]) * FRAC_1_SQRT_2,
                (u1[1] + u2[1]) * FRAC_1_SQRT_2,
            ];
            let center = [p_bt[0] + s * u_diag[0], p_bt[1] + s * u_diag[1]];

            let p_entry_1 = [
                p_bt[0] - (r * SQRT_2) * u2[0],
                p_bt[1] - (r * SQRT_2) * u2[1],
            ];
            let p_arc_start = [center[0] - r * v_perp[0], center[1] - r * v_perp[1]];
            let p_arc_end = [center[0] + r * v_perp[0], center[1] + r * v_perp[1]];
            let p_entry_2 = [
                p_bt[0] + (r * SQRT_2) * u1[0],
                p_bt[1] + (r * SQRT_2) * u1[1],
            ];

            push_line(segs, cursor, p_entry_1);
            push_line(segs, cursor, p_arc_start);
            if matches!(trim.relief, ReliefKind::Obround { .. }) {
                let start_ang = (p_arc_start[1] - center[1]).atan2(p_arc_start[0] - center[0]);
                push_arc(segs, cursor, center, r, start_ang, -PI)?;
            } else {
                let p_sq_1 = [
                    p_arc_start[0] + r * u_diag[0],
                    p_arc_start[1] + r * u_diag[1],
                ];
                let p_sq_2 = [p_arc_end[0] + r * u_diag[0], p_arc_end[1] + r * u_diag[1]];
                push_line(segs, cursor, p_sq_1);
                push_line(segs, cursor, p_sq_2);
                push_line(segs, cursor, p_arc_end);
            }
            push_line(segs, cursor, p_entry_2);
            push_line(segs, cursor, p_next_outer);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_transition_relief(
    segs: &mut Vec<ProfileSegment2d>,
    cursor: &mut [f64; 2],
    frame: &EdgeFrame,
    s_pos: &mut f64,
    s_target: f64,
    n_ext: f64,
    flange: &ResolvedFlange,
    is_entering: bool,
    part: &SheetMetalPart,
) -> Result<(), FeatureError> {
    let min_dim = part.base_width_mm.min(part.base_depth_mm);
    let max_d = (0.3 * min_dim).max(0.1);
    let max_w = (0.25 * (flange.s_end - flange.s_start)).max(0.1);

    let (w, d, is_obround, is_round) = match flange.spec.relief {
        ReliefKind::Tear | ReliefKind::Mitered { .. } => {
            if is_entering {
                push_line(segs, cursor, frame.point(s_target, 0.0));
                push_line(segs, cursor, frame.point(s_target, n_ext));
                *s_pos = s_target;
            } else {
                push_line(segs, cursor, frame.point(*s_pos, 0.0));
            }
            return Ok(());
        }
        ReliefKind::Rectangular { width_mm, depth_mm } => (
            width_mm.clamp(0.1, max_w),
            depth_mm.clamp(0.1, max_d),
            false,
            false,
        ),
        ReliefKind::Obround { width_mm, depth_mm } => (
            width_mm.clamp(0.1, max_w),
            depth_mm.clamp(0.1, max_d),
            true,
            false,
        ),
        ReliefKind::RoundCorner { radius_mm } => {
            let r = radius_mm.clamp(0.05, 0.5 * max_w.min(max_d));
            (2.0 * r, 2.0 * r, true, true)
        }
    };

    if is_entering {
        let s_enter = (s_target - w).max(*s_pos);
        let w_eff = s_target - s_enter;
        if w_eff <= EDGE_SNAP_TOL {
            push_line(segs, cursor, frame.point(s_target, 0.0));
            push_line(segs, cursor, frame.point(s_target, n_ext));
            *s_pos = s_target;
            return Ok(());
        }
        let r_eff = 0.5 * w_eff;
        let slot_depth = d.max(r_eff + 0.05);
        let n_in = -(slot_depth - if is_obround { r_eff } else { 0.0 });
        push_line(segs, cursor, frame.point(s_enter, 0.0));
        push_line(segs, cursor, frame.point(s_enter, n_in));
        if is_obround || is_round {
            let center = frame.point(0.5 * (s_enter + s_target), n_in);
            let p_s = frame.point(s_enter, n_in);
            let start_ang = (p_s[1] - center[1]).atan2(p_s[0] - center[0]);
            push_arc(segs, cursor, center, r_eff, start_ang, -PI)?;
        } else {
            push_line(segs, cursor, frame.point(s_target, n_in));
        }
        push_line(segs, cursor, frame.point(s_target, n_ext));
        *s_pos = s_target;
    } else {
        let s_edge = *s_pos;
        let s_exit = (s_edge + w).min(s_target);
        let w_eff = s_exit - s_edge;
        if w_eff <= EDGE_SNAP_TOL {
            push_line(segs, cursor, frame.point(s_edge, 0.0));
            return Ok(());
        }
        let r_eff = 0.5 * w_eff;
        let slot_depth = d.max(r_eff + 0.05);
        let n_in = -(slot_depth - if is_obround { r_eff } else { 0.0 });
        push_line(segs, cursor, frame.point(s_edge, n_in));
        if is_obround || is_round {
            let center = frame.point(0.5 * (s_edge + s_exit), n_in);
            let p_s = frame.point(s_edge, n_in);
            let start_ang = (p_s[1] - center[1]).atan2(p_s[0] - center[0]);
            push_arc(segs, cursor, center, r_eff, start_ang, -PI)?;
        } else {
            push_line(segs, cursor, frame.point(s_exit, n_in));
        }
        push_line(segs, cursor, frame.point(s_exit, 0.0));
        *s_pos = s_exit;
    }

    Ok(())
}

fn build_bend_lines(
    part: &SheetMetalPart,
    resolved: &[ResolvedFlange],
    edge_lists: &[Vec<&ResolvedFlange>; 4],
    trims: &[CornerTrim; 4],
) -> Vec<BendLine2d> {
    let mut lines = Vec::with_capacity(resolved.len());

    for f in resolved {
        let edge_idx = f.edge.ccw_index();
        let prev_corner = (edge_idx + 3) % 4;
        let cur_corner = edge_idx;
        let frame = f.edge.frame(part.base_width_mm, part.base_depth_mm);

        let touches_prev = edge_lists[edge_idx]
            .first()
            .is_some_and(|first| first.spec.id == f.spec.id && f.s_start <= EDGE_SNAP_TOL);
        let touches_next = edge_lists[edge_idx].last().is_some_and(|last| {
            last.spec.id == f.spec.id && f.s_end >= frame.length - EDGE_SNAP_TOL
        });

        let s0 = if touches_prev && trims[prev_corner].both_flanged {
            trims[prev_corner].next_start_s
        } else {
            f.s_start
        };
        let s1 = if touches_next && trims[cur_corner].both_flanged {
            frame.length - trims[cur_corner].prev_end_trim
        } else {
            f.s_end
        };

        let n_center = -f.bend.outside_setback_mm + 0.5 * f.bend.bend_allowance_mm;
        lines.push(BendLine2d {
            flange_id: f.spec.id,
            start: frame.point(s0, n_center),
            end: frame.point(s1, n_center),
            direction: f.spec.direction,
            angle_deg: f.spec.angle_rad.to_degrees(),
            inner_radius_mm: f.spec.inner_radius_mm,
            bend_allowance_mm: f.bend.bend_allowance_mm,
            bend_deduction_mm: f.bend.bend_deduction_mm,
            k_factor: f.bend.effective_k_factor,
            order: f.order,
        });
    }

    lines
}

fn push_line(segs: &mut Vec<ProfileSegment2d>, cursor: &mut [f64; 2], end: [f64; 2]) {
    if dist2(*cursor, end) <= JOIN_TOL {
        return;
    }
    segs.push(ProfileSegment2d::Line {
        start: *cursor,
        end,
    });
    *cursor = end;
}

fn push_arc(
    segs: &mut Vec<ProfileSegment2d>,
    cursor: &mut [f64; 2],
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
) -> Result<(), FeatureError> {
    let arc = ProfileSegment2d::Arc {
        center,
        radius,
        start_angle,
        sweep,
    };
    let end_pt = arc.end_point()?;
    segs.push(arc);
    *cursor = end_pt;
    Ok(())
}

fn compute_outer_bbox_size(outer: &ProfileLoop2d) -> Result<[f64; 2], FeatureError> {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let mut expand = |p: [f64; 2]| {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    };

    for seg in &outer.segments {
        match *seg {
            ProfileSegment2d::Line { start, end } => {
                expand(start);
                expand(end);
            }
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                expand(seg.start_point()?);
                expand(seg.end_point()?);
                for k in 0..4 {
                    let axis_ang = (k as f64) * FRAC_PI_2;
                    if angle_inside_sweep(axis_ang, start_angle, sweep) {
                        let (s, c) = axis_ang.sin_cos();
                        expand([center[0] + radius * c, center[1] + radius * s]);
                    }
                }
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                expand([center[0] - radius, center[1] - radius]);
                expand([center[0] + radius, center[1] + radius]);
            }
            ProfileSegment2d::Nurbs(_) => {
                let (t0, t1) = seg.domain();
                for k in 0..=32 {
                    let t = t0 + (t1 - t0) * ((k as f64) / 32.0);
                    expand(seg.eval(t)?);
                }
            }
        }
    }

    Ok([max_x - min_x, max_y - min_y])
}

fn angle_inside_sweep(ang: f64, start: f64, sweep: f64) -> bool {
    let delta = if sweep >= 0.0 {
        (ang - start).rem_euclid(TAU)
    } else {
        (start - ang).rem_euclid(TAU)
    };
    delta <= sweep.abs() + 1e-12
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;
    use crate::sheet_metal::bend_table::{BendAllowanceModel, compute_bend};
    use crate::sheet_metal::flange::FlangeSpec;

    #[test]
    fn unfold_u_channel_matches_exact_shop_formula_and_true_circles()
    -> Result<(), Box<dyn std::error::Error>> {
        let w = 80.0;
        let d = 50.0;
        let t = 2.0;
        let r = 2.0;
        let leg = 25.0;
        let allowance = BendAllowanceModel::KFactor { k: 0.4 };
        let calc = compute_bend(&allowance, t, r, FRAC_PI_2)?;

        let part = SheetMetalPart {
            name: "U-Channel".to_string(),
            thickness_mm: t,
            base_width_mm: w,
            base_depth_mm: d,
            base_holes: vec![([25.0, 25.0], 4.0), ([55.0, 25.0], 4.0)],
            allowance,
            flanges: vec![
                FlangeSpec::on_edge(
                    1,
                    FlangeEdge::Left,
                    w,
                    d,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
                FlangeSpec::on_edge(
                    2,
                    FlangeEdge::Right,
                    w,
                    d,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
            ],
        };

        let flat = unfold_sheet_metal(&part)?;
        let expected_w = w + 2.0 * leg - 2.0 * calc.bend_deduction_mm;
        assert!((flat.bounding_rect_mm[0] - expected_w).abs() < 1e-9);
        assert!((flat.bounding_rect_mm[1] - d).abs() < 1e-9);

        assert_eq!(flat.profile.holes.len(), 2);
        assert!(flat.profile.holes.iter().all(|h| {
            h.segments.len() == 1 && matches!(h.segments[0], ProfileSegment2d::Circle { .. })
        }));

        assert_eq!(flat.bend_lines.len(), 2);
        let expected_left_x = 0.5 * calc.bend_deduction_mm;
        let expected_right_x = w - 0.5 * calc.bend_deduction_mm;
        assert!((flat.bend_lines[0].start[0] - expected_left_x).abs() < 1e-9);
        assert!((flat.bend_lines[1].start[0] - expected_right_x).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn unfold_four_flange_enclosure_emits_true_arc_obround_reliefs()
    -> Result<(), Box<dyn std::error::Error>> {
        let w = 100.0;
        let d = 60.0;
        let t = 2.0;
        let r = 2.0;
        let leg = 20.0;
        let allowance = BendAllowanceModel::KFactor { k: 0.4 };
        let calc = compute_bend(&allowance, t, r, FRAC_PI_2)?;
        let obround = ReliefKind::Obround {
            width_mm: 2.5,
            depth_mm: 5.0,
        };

        let part = SheetMetalPart {
            name: "Enclosure".to_string(),
            thickness_mm: t,
            base_width_mm: w,
            base_depth_mm: d,
            base_holes: vec![([50.0, 30.0], 5.0)],
            allowance,
            flanges: FlangeEdge::ALL_CCW
                .iter()
                .enumerate()
                .map(|(i, &edge)| {
                    FlangeSpec::on_edge(
                        (i + 1) as u32,
                        edge,
                        w,
                        d,
                        leg,
                        FRAC_PI_2,
                        r,
                        BendDirection::Up,
                        obround,
                    )
                })
                .collect(),
        };

        let flat = unfold_sheet_metal(&part)?;
        let expected_w = w + 2.0 * leg - 2.0 * calc.bend_deduction_mm;
        let expected_d = d + 2.0 * leg - 2.0 * calc.bend_deduction_mm;
        assert!((flat.bounding_rect_mm[0] - expected_w).abs() < 1e-9);
        assert!((flat.bounding_rect_mm[1] - expected_d).abs() < 1e-9);

        let arc_count = flat
            .profile
            .outer
            .segments
            .iter()
            .filter(|s| matches!(s, ProfileSegment2d::Arc { .. }))
            .count();
        assert_eq!(arc_count, 4);
        assert_eq!(flat.bend_lines.len(), 4);
        assert!(flat.relief_warnings.is_empty());
        Ok(())
    }

    #[test]
    fn unfold_partial_flange_emits_true_arc_transition_reliefs()
    -> Result<(), Box<dyn std::error::Error>> {
        let w = 80.0;
        let d = 50.0;
        let t = 2.0;
        let r = 2.0;
        let leg = 20.0;
        let allowance = BendAllowanceModel::KFactor { k: 0.4 };
        let calc = compute_bend(&allowance, t, r, FRAC_PI_2)?;

        let part = SheetMetalPart {
            name: "Partial-Flange-Tab".to_string(),
            thickness_mm: t,
            base_width_mm: w,
            base_depth_mm: d,
            base_holes: Vec::new(),
            allowance,
            flanges: vec![FlangeSpec {
                id: 1,
                edge_start: [20.0, 0.0],
                edge_end: [60.0, 0.0],
                length_mm: leg,
                angle_rad: FRAC_PI_2,
                inner_radius_mm: r,
                direction: BendDirection::Up,
                relief: ReliefKind::Obround {
                    width_mm: 3.0,
                    depth_mm: 5.0,
                },
            }],
        };

        let flat = unfold_sheet_metal(&part)?;
        let expected_d = d + leg - calc.bend_deduction_mm;
        assert!((flat.bounding_rect_mm[0] - w).abs() < 1e-9);
        assert!((flat.bounding_rect_mm[1] - expected_d).abs() < 1e-9);
        let arc_count = flat
            .profile
            .outer
            .segments
            .iter()
            .filter(|s| matches!(s, ProfileSegment2d::Arc { .. }))
            .count();
        assert_eq!(arc_count, 2);
        assert_eq!(flat.bend_lines.len(), 1);
        assert!((flat.bend_lines[0].start[0] - 20.0).abs() < 1e-9);
        assert!((flat.bend_lines[0].end[0] - 60.0).abs() < 1e-9);
        Ok(())
    }
}
