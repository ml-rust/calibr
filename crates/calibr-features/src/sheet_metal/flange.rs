//! Sheet-metal flange specifications and watertight 3D B-Rep solid generation.

use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;

use cadr::brep::{
    BooleanOp, EvolutionHistory, ExtrudeConfig, HoleKind, HoleSpec, OriginFeature, Profile2d,
    ProfileLoop2d, ProfileSegment2d,
};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::kernel::{
    HistoryRoleKind, KernelSolid, SheetBaseEdgeSeg, SheetFlangePatch, enrich_step_history,
    kernel_assemble_sheet_metal_solid, kernel_boolean, kernel_extrude, kernel_hole,
};
use crate::sheet_metal::bend_table::{BendAllowanceModel, BendCalculation, compute_bend};
use crate::sheet_metal::relief::ReliefKind;

const EDGE_TOL: f64 = 1e-6;
const ZERO_RADIUS_TOL: f64 = 1e-9;

/// Bend fold direction relative to the stationary base tab normal (`+Z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BendDirection {
    /// Flange bends upward toward `+Z`.
    Up,
    /// Flange bends downward toward `-Z`.
    Down,
}

/// Canonical edge selector on a rectangular `[0, base_width_mm] x [0, base_depth_mm]` base tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FlangeEdge {
    /// Left boundary (`x = 0`).
    Left,
    /// Right boundary (`x = base_width_mm`).
    Right,
    /// Front boundary (`y = 0`).
    Front,
    /// Back boundary (`y = base_depth_mm`).
    Back,
}

impl FlangeEdge {
    /// All four rectangle edges in counter-clockwise traversal order (`Front -> Right -> Back -> Left`).
    pub const ALL_CCW: [Self; 4] = [Self::Front, Self::Right, Self::Back, Self::Left];

    /// Returns `(edge_start, edge_end)` in counter-clockwise order on `[0, base_width_mm] x [0, base_depth_mm]`.
    pub fn endpoints(self, base_width_mm: f64, base_depth_mm: f64) -> ([f64; 2], [f64; 2]) {
        match self {
            Self::Front => ([0.0, 0.0], [base_width_mm, 0.0]),
            Self::Right => ([base_width_mm, 0.0], [base_width_mm, base_depth_mm]),
            Self::Back => ([base_width_mm, base_depth_mm], [0.0, base_depth_mm]),
            Self::Left => ([0.0, base_depth_mm], [0.0, 0.0]),
        }
    }

    /// Classifies a 2D boundary segment `[start, end]` onto one edge of `[0, width] x [0, depth]`.
    pub fn from_segment(
        start: [f64; 2],
        end: [f64; 2],
        base_width_mm: f64,
        base_depth_mm: f64,
    ) -> Option<Self> {
        if (start[1] - 0.0).abs() <= EDGE_TOL && (end[1] - 0.0).abs() <= EDGE_TOL {
            Some(Self::Front)
        } else if (start[0] - base_width_mm).abs() <= EDGE_TOL
            && (end[0] - base_width_mm).abs() <= EDGE_TOL
        {
            Some(Self::Right)
        } else if (start[1] - base_depth_mm).abs() <= EDGE_TOL
            && (end[1] - base_depth_mm).abs() <= EDGE_TOL
        {
            Some(Self::Back)
        } else if (start[0] - 0.0).abs() <= EDGE_TOL && (end[0] - 0.0).abs() <= EDGE_TOL {
            Some(Self::Left)
        } else {
            None
        }
    }

    pub(crate) fn frame(self, base_width_mm: f64, base_depth_mm: f64) -> EdgeFrame {
        match self {
            Self::Front => EdgeFrame {
                origin: [0.0, 0.0],
                tangent: [1.0, 0.0],
                out_normal: [0.0, -1.0],
                length: base_width_mm,
            },
            Self::Right => EdgeFrame {
                origin: [base_width_mm, 0.0],
                tangent: [0.0, 1.0],
                out_normal: [1.0, 0.0],
                length: base_depth_mm,
            },
            Self::Back => EdgeFrame {
                origin: [base_width_mm, base_depth_mm],
                tangent: [-1.0, 0.0],
                out_normal: [0.0, 1.0],
                length: base_width_mm,
            },
            Self::Left => EdgeFrame {
                origin: [0.0, base_depth_mm],
                tangent: [0.0, -1.0],
                out_normal: [-1.0, 0.0],
                length: base_depth_mm,
            },
        }
    }

    /// Returns the zero-based counter-clockwise edge index (`Front=0, Right=1, Back=2, Left=3`).
    pub(crate) const fn ccw_index(self) -> usize {
        match self {
            Self::Front => 0,
            Self::Right => 1,
            Self::Back => 2,
            Self::Left => 3,
        }
    }

    /// Returns the opposite edge on the rectangular base tab.
    pub(crate) const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::Front => Self::Back,
            Self::Back => Self::Front,
        }
    }
}

/// Parametric specification for a single bent sheet-metal flange on the base tab.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlangeSpec {
    /// Stable flange identifier used in bend lines and press-brake sequences.
    pub id: u32,
    /// Start endpoint `[x, y]` of the flange edge on the base tab in millimeters.
    pub edge_start: [f64; 2],
    /// End endpoint `[x, y]` of the flange edge on the base tab in millimeters.
    pub edge_end: [f64; 2],
    /// Outside mold line leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` toward `+Z` or `Down` toward `-Z`).
    pub direction: BendDirection,
    /// Corner or transition relief cutout applied at flange ends.
    pub relief: ReliefKind,
}

impl FlangeSpec {
    /// Constructs a full-edge [`FlangeSpec`] along canonical [`FlangeEdge`] on `[0, width] x [0, depth]`.
    #[allow(clippy::too_many_arguments)]
    pub fn on_edge(
        id: u32,
        edge: FlangeEdge,
        base_width_mm: f64,
        base_depth_mm: f64,
        length_mm: f64,
        angle_rad: f64,
        inner_radius_mm: f64,
        direction: BendDirection,
        relief: ReliefKind,
    ) -> Self {
        let (edge_start, edge_end) = edge.endpoints(base_width_mm, base_depth_mm);
        Self {
            id,
            edge_start,
            edge_end,
            length_mm,
            angle_rad,
            inner_radius_mm,
            direction,
            relief,
        }
    }
}

/// Parametric sheet-metal part defined by a stationary rectangular base tab, mounting holes, and flanges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetMetalPart {
    /// Human-readable part name.
    pub name: String,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Base tab outside mold line width along `+X` in millimeters (`> 0`).
    pub base_width_mm: f64,
    /// Base tab outside mold line depth along `+Y` in millimeters (`> 0`).
    pub base_depth_mm: f64,
    /// Circular through-holes `(center_xy_mm, radius_mm)` on the stationary base tab.
    pub base_holes: Vec<([f64; 2], f64)>,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
    /// Bent flanges attached to the base tab perimeter.
    pub flanges: Vec<FlangeSpec>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EdgeFrame {
    pub(crate) origin: [f64; 2],
    pub(crate) tangent: [f64; 2],
    pub(crate) out_normal: [f64; 2],
    pub(crate) length: f64,
}

impl EdgeFrame {
    #[inline]
    pub(crate) fn point(&self, s: f64, n: f64) -> [f64; 2] {
        [
            self.origin[0] + s * self.tangent[0] + n * self.out_normal[0],
            self.origin[1] + s * self.tangent[1] + n * self.out_normal[1],
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedFlange {
    pub(crate) order: usize,
    pub(crate) spec: FlangeSpec,
    pub(crate) edge: FlangeEdge,
    pub(crate) s_start: f64,
    pub(crate) s_end: f64,
    pub(crate) bend: BendCalculation,
}

pub(crate) fn resolve_part_flanges(
    part: &SheetMetalPart,
) -> Result<Vec<ResolvedFlange>, FeatureError> {
    if !part.thickness_mm.is_finite() || part.thickness_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "sheet thickness_mm must be finite and positive, got {}",
            part.thickness_mm
        )));
    }
    if !part.base_width_mm.is_finite() || part.base_width_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "base_width_mm must be finite and positive, got {}",
            part.base_width_mm
        )));
    }
    if !part.base_depth_mm.is_finite() || part.base_depth_mm <= 0.0 {
        return Err(FeatureError::InvalidParameter(format!(
            "base_depth_mm must be finite and positive, got {}",
            part.base_depth_mm
        )));
    }

    for (idx, &(center, radius)) in part.base_holes.iter().enumerate() {
        if !center[0].is_finite() || !center[1].is_finite() {
            return Err(FeatureError::InvalidParameter(format!(
                "base_hole {idx} center has non-finite coordinates"
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "base_hole {idx} radius must be finite and positive, got {radius}"
            )));
        }
        if center[0] - radius <= EDGE_TOL
            || center[0] + radius >= part.base_width_mm - EDGE_TOL
            || center[1] - radius <= EDGE_TOL
            || center[1] + radius >= part.base_depth_mm - EDGE_TOL
        {
            return Err(FeatureError::InvalidParameter(format!(
                "base_hole {idx} at {center:?} (r={radius}) lies outside base tab bounds"
            )));
        }
    }

    let mut seen_ids = BTreeSet::new();
    let mut resolved = Vec::with_capacity(part.flanges.len());

    for (order, &spec) in part.flanges.iter().enumerate() {
        if !seen_ids.insert(spec.id) {
            return Err(FeatureError::InvalidParameter(format!(
                "duplicate flange id {}",
                spec.id
            )));
        }
        if !spec.edge_start[0].is_finite()
            || !spec.edge_start[1].is_finite()
            || !spec.edge_end[0].is_finite()
            || !spec.edge_end[1].is_finite()
        {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} endpoints contain non-finite coordinates",
                spec.id
            )));
        }
        if !spec.length_mm.is_finite() || spec.length_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} length_mm must be finite and positive, got {}",
                spec.id, spec.length_mm
            )));
        }

        let Some(edge) = FlangeEdge::from_segment(
            spec.edge_start,
            spec.edge_end,
            part.base_width_mm,
            part.base_depth_mm,
        ) else {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} edge [{:?} -> {:?}] does not lie on [0, {}] x [0, {}] base boundary",
                spec.id, spec.edge_start, spec.edge_end, part.base_width_mm, part.base_depth_mm
            )));
        };

        let frame = edge.frame(part.base_width_mm, part.base_depth_mm);
        let s0 = (spec.edge_start[0] - frame.origin[0]) * frame.tangent[0]
            + (spec.edge_start[1] - frame.origin[1]) * frame.tangent[1];
        let s1 = (spec.edge_end[0] - frame.origin[0]) * frame.tangent[0]
            + (spec.edge_end[1] - frame.origin[1]) * frame.tangent[1];
        let s_start = s0.min(s1);
        let s_end = s0.max(s1);
        if s_start < -EDGE_TOL || s_end > frame.length + EDGE_TOL || s_end - s_start <= EDGE_TOL {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} span [{s_start}, {s_end}] is out of edge range [0, {}]",
                spec.id, frame.length
            )));
        }
        let s_start = s_start.clamp(0.0, frame.length);
        let s_end = s_end.clamp(0.0, frame.length);

        let bend = compute_bend(
            &part.allowance,
            part.thickness_mm,
            spec.inner_radius_mm,
            spec.angle_rad,
        )?;

        resolved.push(ResolvedFlange {
            order,
            spec,
            edge,
            s_start,
            s_end,
            bend,
        });
    }

    // Check non-overlap along each edge and ensure opposite bend tangent setbacks fit inside base.
    let mut ossb_max = [0.0_f64; 4];
    for (edge_idx, max_slot) in ossb_max.iter_mut().enumerate() {
        let edge = FlangeEdge::ALL_CCW[edge_idx];
        let mut on_edge: Vec<&ResolvedFlange> =
            resolved.iter().filter(|f| f.edge == edge).collect();
        on_edge.sort_by(|a, b| a.s_start.total_cmp(&b.s_start));
        for w in on_edge.windows(2) {
            if w[1].s_start < w[0].s_end - EDGE_TOL {
                return Err(FeatureError::InvalidParameter(format!(
                    "flanges {} and {} overlap on {:?}",
                    w[0].spec.id, w[1].spec.id, edge
                )));
            }
        }
        for f in &on_edge {
            *max_slot = (*max_slot).max(f.bend.outside_setback_mm);
        }
    }

    // Front/Back (indices 0, 2) consume depth; Right/Left (indices 1, 3) consume width.
    if ossb_max[1] + ossb_max[3] >= part.base_width_mm - EDGE_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "left/right bend setbacks ({:.3} mm) exceed base_width_mm ({:.3} mm)",
            ossb_max[1] + ossb_max[3],
            part.base_width_mm
        )));
    }
    if ossb_max[0] + ossb_max[2] >= part.base_depth_mm - EDGE_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "front/back bend setbacks ({:.3} mm) exceed base_depth_mm ({:.3} mm)",
            ossb_max[0] + ossb_max[2],
            part.base_depth_mm
        )));
    }

    Ok(resolved)
}

pub(crate) fn group_flanges_by_edge(resolved: &[ResolvedFlange]) -> [Vec<&ResolvedFlange>; 4] {
    let mut lists: [Vec<&ResolvedFlange>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for f in resolved {
        lists[f.edge.ccw_index()].push(f);
    }
    for list in &mut lists {
        list.sort_by(|a, b| a.s_start.total_cmp(&b.s_start));
    }
    lists
}

/// Builds a watertight manifold 3D B-Rep solid for `part` through [`crate::kernel`].
///
/// Extrudes the stationary base tab with `thickness_mm`, constructs bent flange walls
/// positioned at the bend tangent lines (`base_edge - OSSB * out_normal`) with exact
/// cylindrical bend radii and bend angles `angle_rad`, unions them cleanly, and cuts
/// all circular `base_holes`.
pub fn build_sheet_metal_solid(
    part: &SheetMetalPart,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let resolved = resolve_part_flanges(part)?;
    for f in &resolved {
        if f.spec.length_mm <= f.bend.outside_setback_mm + EDGE_TOL {
            return Err(FeatureError::InvalidParameter(format!(
                "flange {} length_mm ({:.3}) must exceed outside setback ({:.3})",
                f.spec.id, f.spec.length_mm, f.bend.outside_setback_mm
            )));
        }
    }

    if resolved.is_empty() {
        let outer = ProfileLoop2d::polygon(&[
            [0.0, 0.0],
            [part.base_width_mm, 0.0],
            [part.base_width_mm, part.base_depth_mm],
            [0.0, part.base_depth_mm],
        ])?;
        let mut holes = Vec::with_capacity(part.base_holes.len());
        for &(center, radius) in &part.base_holes {
            holes.push(ProfileLoop2d::circle(center, radius)?);
        }
        let prof = Profile2d::xy(outer, holes)?;
        return kernel_extrude(&prof, ExtrudeConfig::new(part.thickness_mm, false, origin));
    }

    if let Some((solid, hist)) = try_build_single_extrude_channel(part, &resolved, origin)? {
        return drill_base_holes(part, solid, hist, origin, 1);
    }

    build_multi_flange_solid(part, &resolved, origin)
}

/// Single-extrusion path for 1-flange L-brackets and 2-flange opposite full-edge U-channels.
fn try_build_single_extrude_channel(
    part: &SheetMetalPart,
    resolved: &[ResolvedFlange],
    origin: OriginFeature,
) -> Result<Option<(KernelSolid, EvolutionHistory)>, FeatureError> {
    if resolved.len() > 2 {
        return Ok(None);
    }

    let is_lr = resolved.iter().all(|f| {
        matches!(f.edge, FlangeEdge::Left | FlangeEdge::Right)
            && f.s_start <= EDGE_TOL
            && f.s_end >= part.base_depth_mm - EDGE_TOL
    });
    let is_fb = resolved.iter().all(|f| {
        matches!(f.edge, FlangeEdge::Front | FlangeEdge::Back)
            && f.s_start <= EDGE_TOL
            && f.s_end >= part.base_width_mm - EDGE_TOL
    });

    if !is_lr && !is_fb {
        return Ok(None);
    }

    let (plane_origin, u_axis, v_axis, span, extrude_len, left_flange, right_flange) = if is_lr {
        let left = resolved.iter().find(|f| f.edge == FlangeEdge::Left);
        let right = resolved.iter().find(|f| f.edge == FlangeEdge::Right);
        (
            [0.0, part.base_depth_mm, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            part.base_width_mm,
            part.base_depth_mm,
            left,
            right,
        )
    } else {
        let front = resolved.iter().find(|f| f.edge == FlangeEdge::Front);
        let back = resolved.iter().find(|f| f.edge == FlangeEdge::Back);
        (
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            part.base_depth_mm,
            part.base_width_mm,
            front,
            back,
        )
    };

    let t = part.thickness_mm;
    let u_left = left_flange.map_or(0.0, |f| f.bend.outside_setback_mm);
    let u_right = right_flange.map_or(span, |f| span - f.bend.outside_setback_mm);
    if u_right <= u_left + EDGE_TOL {
        return Err(FeatureError::InvalidParameter(
            "opposing bend tangent lines cross inside base tab".to_string(),
        ));
    }

    let mut segs = Vec::with_capacity(14);
    segs.push(ProfileSegment2d::Line {
        start: [u_left, 0.0],
        end: [u_right, 0.0],
    });

    match right_flange {
        Some(rf) => push_flange_cross_section(&mut segs, u_right, t, rf, false),
        None => segs.push(ProfileSegment2d::Line {
            start: [u_right, 0.0],
            end: [u_right, t],
        }),
    }

    segs.push(ProfileSegment2d::Line {
        start: [u_right, t],
        end: [u_left, t],
    });

    match left_flange {
        Some(lf) => push_flange_cross_section(&mut segs, u_left, t, lf, true),
        None => segs.push(ProfileSegment2d::Line {
            start: [u_left, t],
            end: [u_left, 0.0],
        }),
    }

    let outer = ProfileLoop2d::from_segments(segs)?;
    let prof = Profile2d::new(plane_origin, u_axis, v_axis, outer, Vec::new())?;
    let res = kernel_extrude(&prof, ExtrudeConfig::new(extrude_len, false, origin))?;
    Ok(Some(res))
}

/// Appends the 2D cross-section segments of one bent flange (`flip_left = false` starts at `(u_bt, 0)`
/// and finishes at `(u_bt, t)`; `flip_left = true` starts at `(u_bt, t)` and finishes at `(u_bt, 0)`).
pub(crate) fn push_flange_cross_section(
    segs: &mut Vec<ProfileSegment2d>,
    u_bt: f64,
    t: f64,
    flange: &ResolvedFlange,
    flip_left: bool,
) {
    let theta = flange.spec.angle_rad;
    let r = flange.spec.inner_radius_mm;
    let leg = flange.spec.length_mm - flange.bend.outside_setback_mm;
    let (sin_t, cos_t) = theta.sin_cos();

    match (flip_left, flange.spec.direction) {
        (false, BendDirection::Up) => {
            let center = [u_bt, t + r];
            let p_out_end = [center[0] + (r + t) * sin_t, center[1] - (r + t) * cos_t];
            let p_in_end = [center[0] + r * sin_t, center[1] - r * cos_t];
            let dir_leg = [cos_t, sin_t];
            let p_tip_out = [
                p_out_end[0] + leg * dir_leg[0],
                p_out_end[1] + leg * dir_leg[1],
            ];
            let p_tip_in = [
                p_in_end[0] + leg * dir_leg[0],
                p_in_end[1] + leg * dir_leg[1],
            ];

            segs.push(ProfileSegment2d::Arc {
                center,
                radius: r + t,
                start_angle: -FRAC_PI_2,
                sweep: theta,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_out_end,
                end: p_tip_out,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_out,
                end: p_tip_in,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_in,
                end: p_in_end,
            });
            if r > ZERO_RADIUS_TOL {
                segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r,
                    start_angle: -FRAC_PI_2 + theta,
                    sweep: -theta,
                });
            }
        }
        (false, BendDirection::Down) => {
            let center = [u_bt, -r];
            let p_in_end = [center[0] + r * sin_t, center[1] + r * cos_t];
            let p_out_end = [center[0] + (r + t) * sin_t, center[1] + (r + t) * cos_t];
            let dir_leg = [cos_t, -sin_t];
            let p_tip_in = [
                p_in_end[0] + leg * dir_leg[0],
                p_in_end[1] + leg * dir_leg[1],
            ];
            let p_tip_out = [
                p_out_end[0] + leg * dir_leg[0],
                p_out_end[1] + leg * dir_leg[1],
            ];

            if r > ZERO_RADIUS_TOL {
                segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r,
                    start_angle: FRAC_PI_2,
                    sweep: -theta,
                });
            }
            segs.push(ProfileSegment2d::Line {
                start: p_in_end,
                end: p_tip_in,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_in,
                end: p_tip_out,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_out,
                end: p_out_end,
            });
            segs.push(ProfileSegment2d::Arc {
                center,
                radius: r + t,
                start_angle: FRAC_PI_2 - theta,
                sweep: theta,
            });
        }
        (true, BendDirection::Up) => {
            let center = [u_bt, t + r];
            let p_in_end = [center[0] - r * sin_t, center[1] - r * cos_t];
            let p_out_end = [center[0] - (r + t) * sin_t, center[1] - (r + t) * cos_t];
            let dir_leg = [-cos_t, sin_t];
            let p_tip_in = [
                p_in_end[0] + leg * dir_leg[0],
                p_in_end[1] + leg * dir_leg[1],
            ];
            let p_tip_out = [
                p_out_end[0] + leg * dir_leg[0],
                p_out_end[1] + leg * dir_leg[1],
            ];

            if r > ZERO_RADIUS_TOL {
                segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r,
                    start_angle: -FRAC_PI_2,
                    sweep: -theta,
                });
            }
            segs.push(ProfileSegment2d::Line {
                start: p_in_end,
                end: p_tip_in,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_in,
                end: p_tip_out,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_out,
                end: p_out_end,
            });
            segs.push(ProfileSegment2d::Arc {
                center,
                radius: r + t,
                start_angle: -FRAC_PI_2 - theta,
                sweep: theta,
            });
        }
        (true, BendDirection::Down) => {
            let center = [u_bt, -r];
            let p_out_end = [center[0] - (r + t) * sin_t, center[1] + (r + t) * cos_t];
            let p_in_end = [center[0] - r * sin_t, center[1] + r * cos_t];
            let dir_leg = [-cos_t, -sin_t];
            let p_tip_out = [
                p_out_end[0] + leg * dir_leg[0],
                p_out_end[1] + leg * dir_leg[1],
            ];
            let p_tip_in = [
                p_in_end[0] + leg * dir_leg[0],
                p_in_end[1] + leg * dir_leg[1],
            ];

            segs.push(ProfileSegment2d::Arc {
                center,
                radius: r + t,
                start_angle: FRAC_PI_2,
                sweep: theta,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_out_end,
                end: p_tip_out,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_out,
                end: p_tip_in,
            });
            segs.push(ProfileSegment2d::Line {
                start: p_tip_in,
                end: p_in_end,
            });
            if r > ZERO_RADIUS_TOL {
                segs.push(ProfileSegment2d::Arc {
                    center,
                    radius: r,
                    start_angle: FRAC_PI_2 + theta,
                    sweep: -theta,
                });
            }
        }
    }
}

fn build_multi_flange_solid(
    part: &SheetMetalPart,
    resolved: &[ResolvedFlange],
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let t = part.thickness_mm;

    let edge_lists = group_flanges_by_edge(resolved);

    let mut reaches_end = [false; 4];
    let mut reaches_start = [false; 4];
    let mut corner_cur_ossb = [0.0_f64; 4];
    let mut corner_next_ossb = [0.0_f64; 4];

    for c in 0..4 {
        let next = (c + 1) % 4;
        let frame_cur = FlangeEdge::ALL_CCW[c].frame(part.base_width_mm, part.base_depth_mm);
        let f_cur = edge_lists[c].last().copied();
        let f_next = edge_lists[next].first().copied();

        let ossb_cur = f_cur.map_or(0.0, |f| f.bend.outside_setback_mm);
        let ossb_next = f_next.map_or(0.0, |f| f.bend.outside_setback_mm);
        let gap_cur = f_cur.map_or(0.0, |f| corner_clearance_gap(&f.spec.relief, t));
        let gap_next = f_next.map_or(0.0, |f| corner_clearance_gap(&f.spec.relief, t));

        let mut end_at_c = f_cur.is_some_and(|f| f.s_end >= frame_cur.length - EDGE_TOL);
        let mut start_at_c = f_next.is_some_and(|f| f.s_start <= EDGE_TOL);

        if let (Some(fc), Some(fnx)) = (f_cur, f_next) {
            let cur_in_zone = fc.s_end > frame_cur.length - ossb_next - gap_cur - EDGE_TOL;
            let next_in_zone = fnx.s_start < ossb_cur + gap_next + EDGE_TOL;
            if (start_at_c && cur_in_zone)
                || (end_at_c && next_in_zone)
                || (cur_in_zone && next_in_zone)
            {
                end_at_c = true;
                start_at_c = true;
            }
        }

        reaches_end[c] = end_at_c;
        reaches_start[c] = start_at_c;
        corner_cur_ossb[c] = if end_at_c { ossb_cur } else { 0.0 };
        corner_next_ossb[c] = if start_at_c { ossb_next } else { 0.0 };
    }

    let mut edge_s_lo = [0.0_f64; 4];
    let mut edge_s_hi = [0.0_f64; 4];
    for e in 0..4 {
        let prev_c = (e + 3) % 4;
        let frame = FlangeEdge::ALL_CCW[e].frame(part.base_width_mm, part.base_depth_mm);
        edge_s_lo[e] = corner_cur_ossb[prev_c];
        edge_s_hi[e] = frame.length - corner_next_ossb[e];
        if edge_s_hi[e] <= edge_s_lo[e] + EDGE_TOL {
            return Err(FeatureError::InvalidParameter(
                "adjacent corner setbacks collapse base core edge".to_string(),
            ));
        }
    }

    let mut edge_spans: [Vec<CoreFlangeSpan<'_>>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for e in 0..4 {
        let prev_c = (e + 3) % 4;
        let cur_c = e;
        let list = &edge_lists[e];
        for (local_idx, &f) in list.iter().enumerate() {
            let gap = corner_clearance_gap(&f.spec.relief, t);
            let first_touch = local_idx == 0 && reaches_start[prev_c];
            let last_touch = local_idx + 1 == list.len() && reaches_end[cur_c];
            let mut s_a = f.s_start.max(edge_s_lo[e]);
            let mut s_b = f.s_end.min(edge_s_hi[e]);

            if (first_touch && reaches_end[prev_c])
                || (!first_touch && corner_cur_ossb[prev_c] > EDGE_TOL)
            {
                s_a = s_a.max(edge_s_lo[e] + gap);
            }

            if (last_touch && reaches_start[cur_c])
                || (!last_touch && corner_next_ossb[cur_c] > EDGE_TOL)
            {
                s_b = s_b.min(edge_s_hi[e] - gap);
            }

            if s_a - edge_s_lo[e] <= EDGE_TOL {
                s_a = edge_s_lo[e];
            }
            if edge_s_hi[e] - s_b <= EDGE_TOL {
                s_b = edge_s_hi[e];
            }

            if s_b <= s_a + EDGE_TOL {
                return Err(FeatureError::InvalidParameter(format!(
                    "flange {} trimmed span [{s_a:.3}, {s_b:.3}] is degenerate",
                    f.spec.id
                )));
            }
            edge_spans[e].push(CoreFlangeSpan {
                flange: f,
                s_a,
                s_b,
                first_touch,
                last_touch,
            });
        }
    }

    let (perimeter, has_recess_steps) =
        build_base_perimeter_segments(part, &edge_s_lo, &edge_s_hi, &edge_spans)?;

    if !has_recess_steps {
        let mut patches = Vec::new();
        let mut step_counter = 0_u32;
        for (e, spans) in edge_spans.iter().enumerate() {
            let frame = FlangeEdge::ALL_CCW[e].frame(part.base_width_mm, part.base_depth_mm);
            for span in spans {
                let f = span.flange;
                let p_end_2d = frame.point(span.s_b, -f.bend.outside_setback_mm);
                let plane_origin = [p_end_2d[0], p_end_2d[1], 0.0];
                let u_axis = [frame.out_normal[0], frame.out_normal[1], 0.0];
                let v_axis = [0.0, 0.0, 1.0];

                let mut segs = Vec::with_capacity(6);
                push_flange_cross_section(&mut segs, 0.0, t, f, false);
                segs.push(ProfileSegment2d::Line {
                    start: [0.0, t],
                    end: [0.0, 0.0],
                });
                let root_side_index =
                    u32::try_from(segs.len().saturating_sub(1)).map_err(|_| {
                        FeatureError::InvalidParameter(
                            "flange segment index overflows u32".to_string(),
                        )
                    })?;
                let f_loop = ProfileLoop2d::from_segments(segs)?;
                let f_prof = Profile2d::new(plane_origin, u_axis, v_axis, f_loop, Vec::new())?;

                let flange_origin =
                    OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_counter));
                step_counter = step_counter.saturating_add(1);
                let (flange_solid, flange_hist) = kernel_extrude(
                    &f_prof,
                    ExtrudeConfig::new(span.s_b - span.s_a, false, flange_origin),
                )?;

                patches.push(SheetFlangePatch {
                    solid: flange_solid,
                    origin: flange_origin,
                    history: flange_hist,
                    root_side_index,
                });
            }
        }

        let sew_origin =
            OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_counter));
        step_counter = step_counter.saturating_add(1);
        let (assembled, sew_hist) =
            kernel_assemble_sheet_metal_solid(t, &perimeter, &patches, sew_origin)?;
        return drill_base_holes(part, assembled, sew_hist, origin, step_counter);
    }

    // Fallback for mid-edge partial flanges with step walls: union extruded flanges
    // overlapping cleanly into the trimmed stationary base core.
    let mut base_pts: Vec<[f64; 2]> = perimeter.iter().map(|seg| seg.p0).collect();
    if base_pts.len() >= 2
        && let (Some(&first_p), Some(&last_p)) = (base_pts.first(), base_pts.last())
        && (first_p[0] - last_p[0]).hypot(first_p[1] - last_p[1]) <= EDGE_TOL
    {
        base_pts.pop();
    }
    let base_outer = ProfileLoop2d::polygon(&base_pts)?;
    let base_prof = Profile2d::xy(base_outer, Vec::new())?;
    let (mut cur_solid, first_hist) =
        kernel_extrude(&base_prof, ExtrudeConfig::new(t, false, origin))?;
    let mut hist_chain = vec![first_hist];
    let mut step_counter = 1_u32;

    let mut ossb_edge_max = [0.0_f64; 4];
    for (edge_idx, max_slot) in ossb_edge_max.iter_mut().enumerate() {
        for f in &edge_lists[edge_idx] {
            *max_slot = (*max_slot).max(f.bend.outside_setback_mm);
        }
    }
    let core_w = part.base_width_mm - ossb_edge_max[1] - ossb_edge_max[3];
    let core_d = part.base_depth_mm - ossb_edge_max[0] - ossb_edge_max[2];

    for (e, spans) in edge_spans.iter().enumerate() {
        let edge = FlangeEdge::ALL_CCW[e];
        let frame = edge.frame(part.base_width_mm, part.base_depth_mm);
        let avail_depth = match edge {
            FlangeEdge::Front | FlangeEdge::Back => core_d,
            FlangeEdge::Left | FlangeEdge::Right => core_w,
        };
        let overlap = 0.5_f64.min(0.4 * avail_depth).max(0.1);

        for span in spans {
            let f = span.flange;
            let p_end_2d = frame.point(span.s_b, -f.bend.outside_setback_mm);
            let plane_origin = [p_end_2d[0], p_end_2d[1], 0.0];
            let u_axis = [frame.out_normal[0], frame.out_normal[1], 0.0];
            let v_axis = [0.0, 0.0, 1.0];

            let mut segs = Vec::with_capacity(8);
            segs.push(ProfileSegment2d::Line {
                start: [-overlap, 0.0],
                end: [0.0, 0.0],
            });
            push_flange_cross_section(&mut segs, 0.0, t, f, false);
            segs.push(ProfileSegment2d::Line {
                start: [0.0, t],
                end: [-overlap, t],
            });
            segs.push(ProfileSegment2d::Line {
                start: [-overlap, t],
                end: [-overlap, 0.0],
            });
            let f_loop = ProfileLoop2d::from_segments(segs)?;
            let f_prof = Profile2d::new(plane_origin, u_axis, v_axis, f_loop, Vec::new())?;

            let flange_origin =
                OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_counter));
            step_counter = step_counter.saturating_add(1);
            let (flange_solid, flange_hist) = kernel_extrude(
                &f_prof,
                ExtrudeConfig::new(span.s_b - span.s_a, false, flange_origin),
            )?;

            let union_origin =
                OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_counter));
            step_counter = step_counter.saturating_add(1);
            let (next_solid, mut bool_hist) =
                kernel_boolean(&cur_solid, &flange_solid, BooleanOp::Union)?;
            enrich_step_history(
                Some((&cur_solid, &hist_chain)),
                Some((&flange_solid, &[flange_hist])),
                &next_solid,
                union_origin,
                HistoryRoleKind::Boolean,
                &mut bool_hist,
            )?;
            cur_solid = next_solid;
            hist_chain.push(bool_hist);
        }
    }

    let final_hist = hist_chain.pop().ok_or_else(|| {
        FeatureError::NonManifold("missing final history after flange union".to_string())
    })?;
    drill_base_holes(part, cur_solid, final_hist, origin, step_counter)
}

#[derive(Debug, Clone, Copy)]
struct CoreFlangeSpan<'a> {
    flange: &'a ResolvedFlange,
    s_a: f64,
    s_b: f64,
    first_touch: bool,
    last_touch: bool,
}

fn corner_clearance_gap(relief: &ReliefKind, thickness_mm: f64) -> f64 {
    match *relief {
        ReliefKind::Rectangular { width_mm, .. } | ReliefKind::Obround { width_mm, .. } => {
            (0.5 * width_mm).max(0.25)
        }
        ReliefKind::RoundCorner { radius_mm } => radius_mm.max(0.25),
        ReliefKind::Mitered { gap_mm } => (0.5 * gap_mm).max(0.25),
        ReliefKind::Tear => (0.25 * thickness_mm).max(0.25),
    }
}

fn build_base_perimeter_segments(
    part: &SheetMetalPart,
    edge_s_lo: &[f64; 4],
    edge_s_hi: &[f64; 4],
    edge_spans: &[Vec<CoreFlangeSpan<'_>>; 4],
) -> Result<(Vec<SheetBaseEdgeSeg>, bool), FeatureError> {
    let mut segs: Vec<SheetBaseEdgeSeg> = Vec::new();
    let mut has_recess_steps = false;

    for (edge_idx, edge) in FlangeEdge::ALL_CCW.iter().enumerate() {
        let frame = edge.frame(part.base_width_mm, part.base_depth_mm);
        let s_lo = edge_s_lo[edge_idx];
        let s_hi = edge_s_hi[edge_idx];
        let spans = &edge_spans[edge_idx];

        let Some(first_span) = spans.first() else {
            push_perimeter_seg(
                &mut segs,
                frame.point(s_lo, 0.0),
                frame.point(s_hi, 0.0),
                false,
            );
            continue;
        };

        let mut cursor = s_lo;
        let mut cur_n = if first_span.first_touch {
            -first_span.flange.bend.outside_setback_mm
        } else {
            0.0
        };

        for span in spans {
            let n_flange = -span.flange.bend.outside_setback_mm;
            if span.s_a > cursor + EDGE_TOL {
                if cur_n.abs() > EDGE_TOL && !span.first_touch {
                    has_recess_steps = true;
                    push_perimeter_seg(
                        &mut segs,
                        frame.point(cursor, cur_n),
                        frame.point(cursor, 0.0),
                        false,
                    );
                    cur_n = 0.0;
                }
                push_perimeter_seg(
                    &mut segs,
                    frame.point(cursor, cur_n),
                    frame.point(span.s_a, cur_n),
                    false,
                );
                cursor = span.s_a;
            }
            if (cur_n - n_flange).abs() > EDGE_TOL {
                has_recess_steps = true;
                push_perimeter_seg(
                    &mut segs,
                    frame.point(cursor, cur_n),
                    frame.point(cursor, n_flange),
                    false,
                );
                cur_n = n_flange;
            }
            push_perimeter_seg(
                &mut segs,
                frame.point(span.s_a, n_flange),
                frame.point(span.s_b, n_flange),
                true,
            );
            cursor = span.s_b;
        }

        let end_n = if spans.last().is_some_and(|s| s.last_touch) {
            cur_n
        } else {
            0.0
        };
        if cursor < s_hi - EDGE_TOL {
            if (cur_n - end_n).abs() > EDGE_TOL {
                has_recess_steps = true;
                push_perimeter_seg(
                    &mut segs,
                    frame.point(cursor, cur_n),
                    frame.point(cursor, end_n),
                    false,
                );
                cur_n = end_n;
            }
            push_perimeter_seg(
                &mut segs,
                frame.point(cursor, cur_n),
                frame.point(s_hi, cur_n),
                false,
            );
        } else if (cur_n - end_n).abs() > EDGE_TOL {
            has_recess_steps = true;
            push_perimeter_seg(
                &mut segs,
                frame.point(cursor, cur_n),
                frame.point(cursor, end_n),
                false,
            );
        }
    }

    if segs.len() < 3 {
        return Err(FeatureError::InvalidParameter(
            "trimmed base core polygon collapsed".to_string(),
        ));
    }
    Ok((segs, has_recess_steps))
}

fn push_perimeter_seg(
    segs: &mut Vec<SheetBaseEdgeSeg>,
    p0: [f64; 2],
    p1: [f64; 2],
    covered_by_flange: bool,
) {
    if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) <= EDGE_TOL {
        return;
    }
    let snapped_p0 = segs.last().map_or(p0, |prev| prev.p1);
    segs.push(SheetBaseEdgeSeg {
        p0: snapped_p0,
        p1,
        covered_by_flange,
    });
}

pub(crate) fn drill_base_holes(
    part: &SheetMetalPart,
    mut solid: KernelSolid,
    first_hist: EvolutionHistory,
    origin: OriginFeature,
    mut step_counter: u32,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    if part.base_holes.is_empty() {
        solid.validate()?;
        return Ok((solid, first_hist));
    }

    let t = part.thickness_mm;
    let mut hist_chain = vec![first_hist];

    for &(center, radius) in &part.base_holes {
        let hole_origin =
            OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_counter));
        step_counter = step_counter.saturating_add(1);
        let spec = HoleSpec::new(
            [center[0], center[1], t],
            [0.0, 0.0, -1.0],
            HoleKind::blind(2.0 * radius, t + 0.25),
            hole_origin,
        );
        let (next_solid, mut hole_hist) = kernel_hole(&solid, spec)?;
        enrich_step_history(
            Some((&solid, &hist_chain)),
            None,
            &next_solid,
            hole_origin,
            HistoryRoleKind::Boolean,
            &mut hole_hist,
        )?;
        solid = next_solid;
        hist_chain.push(hole_hist);
    }

    solid.validate()?;
    let final_hist = hist_chain.pop().ok_or_else(|| {
        FeatureError::NonManifold("missing final history after base hole cutting".to_string())
    })?;
    Ok((solid, final_hist))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use super::*;

    #[test]
    fn u_bracket_with_mounting_holes_builds_manifold_solid()
    -> Result<(), Box<dyn std::error::Error>> {
        let width = 60.0;
        let depth = 40.0;
        let t = 2.0;
        let r = 2.0;
        let leg = 20.0;

        let part = SheetMetalPart {
            name: "U-Bracket".to_string(),
            thickness_mm: t,
            base_width_mm: width,
            base_depth_mm: depth,
            base_holes: vec![([20.0, 20.0], 3.0), ([40.0, 20.0], 3.0)],
            allowance: BendAllowanceModel::KFactor { k: 0.4 },
            flanges: vec![
                FlangeSpec::on_edge(
                    1,
                    FlangeEdge::Left,
                    width,
                    depth,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
                FlangeSpec::on_edge(
                    2,
                    FlangeEdge::Right,
                    width,
                    depth,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    ReliefKind::Tear,
                ),
            ],
        };

        let (solid, _hist) = build_sheet_metal_solid(&part, OriginFeature::new(10, 0))?;
        let topo = solid.model.check_manifold_and_euler(solid.solid)?;
        assert_eq!(topo.genus, 2);
        assert_eq!(topo.shells, 1);

        // Exact volume = depth * t * (base_flat + 2*(arc_mid + leg_flat)) - 2 * pi * r^2 * t.
        let ossb = r + t;
        let base_flat = width - 2.0 * ossb;
        let leg_flat = leg - ossb;
        let bend_mid_arc = FRAC_PI_2 * (r + 0.5 * t);
        let solid_area = base_flat + 2.0 * (bend_mid_arc + leg_flat);
        let expected_vol = depth * t * solid_area - 2.0 * PI * 9.0 * t;
        let props = solid.mass_properties(1.0)?;
        assert!((props.volume - expected_vol).abs() < 1e-4);
        assert!((props.bounding_box.0[0] - 0.0).abs() < 1e-9);
        assert!((props.bounding_box.1[0] - width).abs() < 1e-9);
        assert!((props.bounding_box.1[2] - leg).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn adjacent_corner_bracket_with_hole_builds_manifold_solid()
    -> Result<(), Box<dyn std::error::Error>> {
        let width = 50.0;
        let depth = 40.0;
        let t = 2.0;
        let r = 2.0;
        let leg = 15.0;
        let relief = ReliefKind::Obround {
            width_mm: 2.0,
            depth_mm: 5.0,
        };

        let part = SheetMetalPart {
            name: "Corner-Bracket".to_string(),
            thickness_mm: t,
            base_width_mm: width,
            base_depth_mm: depth,
            base_holes: vec![([20.0, 20.0], 3.0)],
            allowance: BendAllowanceModel::KFactor { k: 0.4 },
            flanges: vec![
                FlangeSpec::on_edge(
                    1,
                    FlangeEdge::Front,
                    width,
                    depth,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    relief,
                ),
                FlangeSpec::on_edge(
                    2,
                    FlangeEdge::Right,
                    width,
                    depth,
                    leg,
                    FRAC_PI_2,
                    r,
                    BendDirection::Up,
                    relief,
                ),
            ],
        };

        let (solid, _hist) = build_sheet_metal_solid(&part, OriginFeature::new(11, 0))?;
        let topo = solid.model.check_manifold_and_euler(solid.solid)?;
        assert_eq!(topo.genus, 1);
        assert_eq!(topo.shells, 1);

        let ossb = r + t;
        let gap = 1.0;
        let base_vol = (width - ossb) * (depth - ossb) * t;
        let flange_area = t * (FRAC_PI_2 * (r + 0.5 * t) + (leg - ossb));
        let span_front = width - ossb - gap;
        let span_right = depth - ossb - gap;
        let expected_vol = base_vol + (span_front + span_right) * flange_area - PI * 9.0 * t;
        let props = solid.mass_properties(1.0)?;
        assert!((props.volume - expected_vol).abs() < 1e-4);
        assert!((props.bounding_box.0[0] - 0.0).abs() < 1e-9);
        assert!((props.bounding_box.1[0] - width).abs() < 1e-9);
        assert!((props.bounding_box.0[1] - 0.0).abs() < 1e-9);
        assert!((props.bounding_box.1[1] - depth).abs() < 1e-9);
        Ok(())
    }
}
