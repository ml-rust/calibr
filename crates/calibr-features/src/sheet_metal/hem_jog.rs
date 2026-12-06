//! Sheet-metal hem (180-degree closed/teardrop fold) and jog (stepped bend pair) features.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI};

use cadr::brep::{
    EvolutionHistory, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::kernel::{
    KernelSolid, SheetBaseEdgeSeg, SheetFlangePatch, kernel_assemble_sheet_metal_solid,
    kernel_extrude,
};
use crate::sheet_metal::bend_table::compute_bend;
use crate::sheet_metal::flange::{
    BendDirection, FlangeEdge, SheetMetalPart, build_sheet_metal_solid, drill_base_holes,
    push_flange_cross_section, resolve_part_flanges,
};
use crate::sheet_metal::unfold::{BendLine2d, FlatPattern, unfold_sheet_metal};

const GEOM_TOL: f64 = 1e-6;
const MIN_CLOSED_HEM_RADIUS_FACTOR: f64 = 0.25;

/// Fold profile family for a 180-degree sheet-metal hem.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HemKind {
    /// Tight 180-degree folded hem returning parallel to the parent sheet.
    Closed,
    /// Open teardrop 180-degree hem with explicit interior clearance `gap_mm > 0`.
    Teardrop {
        /// Interior gap between the return leg and parent sheet in millimeters (`> 0`).
        gap_mm: f64,
    },
}

/// Parametric 180-degree sheet-metal hem attached to a base perimeter edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HemSpec {
    /// Stable feature identifier used in flat-pattern bend lines.
    pub id: u32,
    /// Base perimeter edge where the hem attaches.
    pub edge: FlangeEdge,
    /// Straight return leg length in millimeters (`> 0`).
    pub length_mm: f64,
    /// Nominal inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold side (`Up` toward `+Z` or `Down` toward `-Z`).
    pub direction: BendDirection,
    /// Closed or teardrop hem profile.
    pub kind: HemKind,
}

impl HemSpec {
    /// Returns the effective non-degenerate inside bend radius in millimeters.
    pub fn effective_inner_radius(&self, thickness_mm: f64) -> Result<f64, FeatureError> {
        if !self.inner_radius_mm.is_finite() || self.inner_radius_mm < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "hem {} inner_radius_mm must be finite and non-negative, got {}",
                self.id, self.inner_radius_mm
            )));
        }
        match self.kind {
            HemKind::Closed => Ok(self
                .inner_radius_mm
                .max(MIN_CLOSED_HEM_RADIUS_FACTOR * thickness_mm)),
            HemKind::Teardrop { gap_mm } => {
                if !gap_mm.is_finite() || gap_mm <= 0.0 {
                    return Err(FeatureError::InvalidParameter(format!(
                        "hem {} teardrop gap_mm must be finite and positive, got {gap_mm}",
                        self.id
                    )));
                }
                Ok(self.inner_radius_mm.max(0.5 * gap_mm))
            }
        }
    }
}

/// Parametric stepped offset bend pair (jog) attached to a base perimeter edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JogSpec {
    /// Stable feature identifier used in flat-pattern bend lines.
    pub id: u32,
    /// Base perimeter edge where the jog attaches.
    pub edge: FlangeEdge,
    /// Vertical step offset between the base tab and jogged deck in millimeters (`> 0`).
    pub offset_mm: f64,
    /// Flat horizontal run length beyond the second bend in millimeters (`> 0`).
    pub run_mm: f64,
    /// Bend angle of each opposing bend in radians (`0 < angle_rad <= PI/2`).
    pub angle_rad: f64,
    /// Inside bend radius of both jog bends in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Step direction (`Up` toward `+Z` or `Down` toward `-Z`).
    pub direction: BendDirection,
}

/// Complete sheet-metal model combining a base tab, edge flanges, hems, and jogs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SheetMetalModel {
    /// Base tab, mounting holes, bend allowance model, and edge flanges.
    pub part: SheetMetalPart,
    /// 180-degree hems attached to perimeter edges.
    pub hems: Vec<HemSpec>,
    /// Stepped offset bend pairs attached to perimeter edges.
    pub jogs: Vec<JogSpec>,
}

impl SheetMetalModel {
    /// Wraps a [`SheetMetalPart`] with empty hem and jog lists.
    pub fn new(part: SheetMetalPart) -> Self {
        Self {
            part,
            hems: Vec::new(),
            jogs: Vec::new(),
        }
    }
}

/// Builds a watertight manifold 3D B-Rep solid for `model` including base tab, edge flanges,
/// 180-degree hems, and stepped jog bend pairs via exact topological face sewing.
pub fn build_sheet_metal_model_solid(
    model: &SheetMetalModel,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    validate_hems_and_jogs(model)?;

    if model.hems.is_empty() && model.jogs.is_empty() {
        return build_sheet_metal_solid(&model.part, origin);
    }

    let part = &model.part;
    let t = part.thickness_mm;
    let resolved_flanges = resolve_part_flanges(part)?;

    let mut ossb_by_edge = [0.0_f64; 4];
    for f in &resolved_flanges {
        let idx = f.edge.ccw_index();
        ossb_by_edge[idx] = ossb_by_edge[idx].max(f.bend.outside_setback_mm);
    }

    let x_lo = ossb_by_edge[FlangeEdge::Left.ccw_index()];
    let x_hi = part.base_width_mm - ossb_by_edge[FlangeEdge::Right.ccw_index()];
    let y_lo = ossb_by_edge[FlangeEdge::Front.ccw_index()];
    let y_hi = part.base_depth_mm - ossb_by_edge[FlangeEdge::Back.ccw_index()];
    if x_hi <= x_lo + GEOM_TOL || y_hi <= y_lo + GEOM_TOL {
        return Err(FeatureError::InvalidParameter(
            "sheet-metal bend setbacks collapse base core".to_string(),
        ));
    }

    let core_edges = [
        ([x_lo, y_lo], [1.0, 0.0], [0.0, -1.0], x_hi - x_lo), // Front
        ([x_hi, y_lo], [0.0, 1.0], [1.0, 0.0], y_hi - y_lo),  // Right
        ([x_hi, y_hi], [-1.0, 0.0], [0.0, 1.0], x_hi - x_lo), // Back
        ([x_lo, y_hi], [0.0, -1.0], [-1.0, 0.0], y_hi - y_lo), // Left
    ];

    let mut occupied = [false; 4];
    for f in &resolved_flanges {
        occupied[f.edge.ccw_index()] = true;
    }
    for h in &model.hems {
        occupied[h.edge.ccw_index()] = true;
    }
    for j in &model.jogs {
        occupied[j.edge.ccw_index()] = true;
    }

    let mut perimeter: Vec<SheetBaseEdgeSeg> = Vec::new();
    let mut patches: Vec<SheetFlangePatch> = Vec::new();
    let mut step_idx = 0_u32;

    for (edge_idx, &(e_orig, e_tan, e_out, e_len)) in core_edges.iter().enumerate() {
        let edge = FlangeEdge::ALL_CCW[edge_idx];
        let pt = |s: f64| -> [f64; 2] { [e_orig[0] + s * e_tan[0], e_orig[1] + s * e_tan[1]] };

        if !occupied[edge_idx] {
            perimeter.push(SheetBaseEdgeSeg {
                p0: pt(0.0),
                p1: pt(e_len),
                covered_by_flange: false,
            });
            continue;
        }

        let prev_occ = occupied[(edge_idx + 3) % 4];
        let next_occ = occupied[(edge_idx + 1) % 4];
        let clearance = t;
        let s_a = if prev_occ { clearance } else { 0.0 };
        let s_b = if next_occ { e_len - clearance } else { e_len };
        if s_b <= s_a + GEOM_TOL {
            return Err(FeatureError::InvalidParameter(format!(
                "sheet-metal edge {edge:?} has degenerate clear span [{s_a}, {s_b}]"
            )));
        }

        if s_a > GEOM_TOL {
            perimeter.push(SheetBaseEdgeSeg {
                p0: pt(0.0),
                p1: pt(s_a),
                covered_by_flange: false,
            });
        }
        perimeter.push(SheetBaseEdgeSeg {
            p0: pt(s_a),
            p1: pt(s_b),
            covered_by_flange: true,
        });
        if e_len - s_b > GEOM_TOL {
            perimeter.push(SheetBaseEdgeSeg {
                p0: pt(s_b),
                p1: pt(e_len),
                covered_by_flange: false,
            });
        }

        let mut segs: Vec<ProfileSegment2d> = Vec::new();
        if let Some(f) = resolved_flanges.iter().find(|f| f.edge == edge) {
            push_flange_cross_section(&mut segs, 0.0, t, f, false);
        } else if let Some(hem) = model.hems.iter().find(|h| h.edge == edge) {
            push_hem_cross_section(&mut segs, t, hem)?;
        } else if let Some(jog) = model.jogs.iter().find(|j| j.edge == edge) {
            push_jog_cross_section(&mut segs, t, jog)?;
        }
        segs.push(ProfileSegment2d::Line {
            start: [0.0, t],
            end: [0.0, 0.0],
        });
        let root_side_index = u32::try_from(segs.len().saturating_sub(1)).map_err(|_| {
            FeatureError::InvalidParameter("sheet patch segment index overflows u32".to_string())
        })?;

        let p_start = pt(s_b);
        let plane_origin = [p_start[0], p_start[1], 0.0];
        let u_axis = [e_out[0], e_out[1], 0.0];
        let v_axis = [0.0, 0.0, 1.0];
        let outer = ProfileLoop2d::from_segments(segs)?;
        let prof = Profile2d::new(plane_origin, u_axis, v_axis, outer, Vec::new())?;

        let patch_origin =
            OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_idx));
        step_idx = step_idx.saturating_add(1);
        let (patch_solid, patch_hist) =
            kernel_extrude(&prof, ExtrudeConfig::new(s_b - s_a, false, patch_origin))?;
        patches.push(SheetFlangePatch {
            solid: patch_solid,
            origin: patch_origin,
            history: patch_hist,
            root_side_index,
        });
    }

    let sew_origin = OriginFeature::new(origin.feature_id, origin.step.saturating_add(step_idx));
    step_idx = step_idx.saturating_add(1);
    let (assembled, sew_hist) =
        kernel_assemble_sheet_metal_solid(t, &perimeter, &patches, sew_origin)?;
    drill_base_holes(part, assembled, sew_hist, origin, step_idx)
}

/// Unfolds `model` (base tab, flanges, hems, and jogs) into a validated true-arc [`FlatPattern`].
pub fn unfold_sheet_metal_model(model: &SheetMetalModel) -> Result<FlatPattern, FeatureError> {
    validate_hems_and_jogs(model)?;

    if model.hems.is_empty() && model.jogs.is_empty() {
        return unfold_sheet_metal(&model.part);
    }

    let part = &model.part;
    let t = part.thickness_mm;

    // Synthesize equivalent flat-pattern edge flanges for hems and jogs so corner reliefs,
    // hole loops, and perimeter continuity stay unified, then emit exact bend lines.
    let mut flat_part = part.clone();
    let mut extra_bend_lines: Vec<BendLine2d> = Vec::new();
    let mut next_order = part.flanges.len();

    for hem in &model.hems {
        let r_hem = hem.effective_inner_radius(t)?;
        let k_eff = compute_bend(&part.allowance, t, r_hem, FRAC_PI_2)?.effective_k_factor;
        let ba_hem = PI * (r_hem + k_eff * t);
        let flat_ext = ba_hem + hem.length_mm;

        // Add synthetic 90-degree equivalent flange whose flat extension matches `ba_hem + length`.
        let ref_bend = compute_bend(&part.allowance, t, r_hem, FRAC_PI_2)?;
        let synth_len = flat_ext + 2.0 * ref_bend.outside_setback_mm - ref_bend.bend_allowance_mm;
        let mut synth = crate::sheet_metal::flange::FlangeSpec::on_edge(
            hem.id,
            hem.edge,
            part.base_width_mm,
            part.base_depth_mm,
            synth_len,
            FRAC_PI_2,
            r_hem,
            hem.direction,
            crate::sheet_metal::relief::ReliefKind::Tear,
        );
        // Inset slightly when an adjacent edge already has a flange.
        let (s_lo, s_hi) = edge_clear_span(part, hem.edge);
        let frame = hem.edge.frame(part.base_width_mm, part.base_depth_mm);
        synth.edge_start = frame.point(s_lo, 0.0);
        synth.edge_end = frame.point(s_hi, 0.0);
        flat_part.flanges.push(synth);

        let n_center = 0.5 * ba_hem;
        extra_bend_lines.push(BendLine2d {
            flange_id: hem.id,
            start: frame.point(s_lo, n_center),
            end: frame.point(s_hi, n_center),
            direction: hem.direction,
            angle_deg: 180.0,
            inner_radius_mm: r_hem,
            bend_allowance_mm: ba_hem,
            bend_deduction_mm: 0.0,
            k_factor: k_eff,
            order: next_order,
        });
        next_order += 1;
    }

    for jog in &model.jogs {
        let bend = compute_bend(&part.allowance, t, jog.inner_radius_mm, jog.angle_rad)?;
        let riser = compute_jog_riser(jog, t)?;
        let flat_ext = 2.0 * bend.bend_allowance_mm + riser + jog.run_mm;

        let synth_len = flat_ext + 2.0 * bend.outside_setback_mm - bend.bend_allowance_mm;
        let mut synth = crate::sheet_metal::flange::FlangeSpec::on_edge(
            jog.id,
            jog.edge,
            part.base_width_mm,
            part.base_depth_mm,
            synth_len,
            jog.angle_rad,
            jog.inner_radius_mm,
            jog.direction,
            crate::sheet_metal::relief::ReliefKind::Tear,
        );
        let (s_lo, s_hi) = edge_clear_span(part, jog.edge);
        let frame = jog.edge.frame(part.base_width_mm, part.base_depth_mm);
        synth.edge_start = frame.point(s_lo, 0.0);
        synth.edge_end = frame.point(s_hi, 0.0);
        flat_part.flanges.push(synth);

        let opp_dir = match jog.direction {
            BendDirection::Up => BendDirection::Down,
            BendDirection::Down => BendDirection::Up,
        };
        let n1 = 0.5 * bend.bend_allowance_mm;
        let n2 = bend.bend_allowance_mm + riser + 0.5 * bend.bend_allowance_mm;
        extra_bend_lines.push(BendLine2d {
            flange_id: jog.id,
            start: frame.point(s_lo, n1),
            end: frame.point(s_hi, n1),
            direction: jog.direction,
            angle_deg: jog.angle_rad.to_degrees(),
            inner_radius_mm: jog.inner_radius_mm,
            bend_allowance_mm: bend.bend_allowance_mm,
            bend_deduction_mm: bend.bend_deduction_mm,
            k_factor: bend.effective_k_factor,
            order: next_order,
        });
        next_order += 1;
        extra_bend_lines.push(BendLine2d {
            flange_id: jog.id,
            start: frame.point(s_lo, n2),
            end: frame.point(s_hi, n2),
            direction: opp_dir,
            angle_deg: jog.angle_rad.to_degrees(),
            inner_radius_mm: jog.inner_radius_mm,
            bend_allowance_mm: bend.bend_allowance_mm,
            bend_deduction_mm: bend.bend_deduction_mm,
            k_factor: bend.effective_k_factor,
            order: next_order,
        });
        next_order += 1;
    }

    let mut flat = unfold_sheet_metal(&flat_part)?;
    let synthetic_ids: BTreeSet<u32> = model
        .hems
        .iter()
        .map(|h| h.id)
        .chain(model.jogs.iter().map(|j| j.id))
        .collect();
    flat.bend_lines
        .retain(|bl| !synthetic_ids.contains(&bl.flange_id));
    flat.bend_lines.extend(extra_bend_lines);
    Ok(flat)
}

fn validate_hems_and_jogs(model: &SheetMetalModel) -> Result<(), FeatureError> {
    let part = &model.part;
    let resolved = resolve_part_flanges(part)?;
    let mut used_ids: BTreeSet<u32> = part.flanges.iter().map(|f| f.id).collect();
    let mut occupied_edges: BTreeSet<FlangeEdge> = resolved.iter().map(|f| f.edge).collect();

    for hem in &model.hems {
        if !used_ids.insert(hem.id) {
            return Err(FeatureError::InvalidParameter(format!(
                "duplicate sheet-metal feature id {}",
                hem.id
            )));
        }
        if !occupied_edges.insert(hem.edge) {
            return Err(FeatureError::InvalidParameter(format!(
                "hem {} edge {:?} is already occupied by another flange, hem, or jog",
                hem.id, hem.edge
            )));
        }
        if !hem.length_mm.is_finite() || hem.length_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "hem {} length_mm must be finite and positive, got {}",
                hem.id, hem.length_mm
            )));
        }
        let _ = hem.effective_inner_radius(part.thickness_mm)?;
    }

    for jog in &model.jogs {
        if !used_ids.insert(jog.id) {
            return Err(FeatureError::InvalidParameter(format!(
                "duplicate sheet-metal feature id {}",
                jog.id
            )));
        }
        if !occupied_edges.insert(jog.edge) {
            return Err(FeatureError::InvalidParameter(format!(
                "jog {} edge {:?} is already occupied by another flange, hem, or jog",
                jog.id, jog.edge
            )));
        }
        if !jog.offset_mm.is_finite() || jog.offset_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "jog {} offset_mm must be finite and positive, got {}",
                jog.id, jog.offset_mm
            )));
        }
        if !jog.run_mm.is_finite() || jog.run_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "jog {} run_mm must be finite and positive, got {}",
                jog.id, jog.run_mm
            )));
        }
        if !jog.angle_rad.is_finite()
            || jog.angle_rad <= GEOM_TOL
            || jog.angle_rad > FRAC_PI_2 + GEOM_TOL
        {
            return Err(FeatureError::InvalidParameter(format!(
                "jog {} angle_rad must be in (0, PI/2], got {}",
                jog.id, jog.angle_rad
            )));
        }
        if !jog.inner_radius_mm.is_finite() || jog.inner_radius_mm < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "jog {} inner_radius_mm must be finite and non-negative, got {}",
                jog.id, jog.inner_radius_mm
            )));
        }
        let _ = compute_jog_riser(jog, part.thickness_mm)?;
    }

    Ok(())
}

fn compute_jog_riser(jog: &JogSpec, t: f64) -> Result<f64, FeatureError> {
    let (sin_t, cos_t) = jog.angle_rad.sin_cos();
    let bend_step = (2.0 * jog.inner_radius_mm + t) * (1.0 - cos_t);
    let riser = (jog.offset_mm - bend_step) / sin_t;
    if !riser.is_finite() || riser <= GEOM_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "jog {} offset_mm ({:.3}) is too small for thickness ({:.3}) and inner_radius ({:.3})",
            jog.id, jog.offset_mm, t, jog.inner_radius_mm
        )));
    }
    Ok(riser)
}

fn edge_clear_span(part: &SheetMetalPart, edge: FlangeEdge) -> (f64, f64) {
    let frame = edge.frame(part.base_width_mm, part.base_depth_mm);
    let resolved = resolve_part_flanges(part).unwrap_or_default();
    let idx = edge.ccw_index();
    let prev_edge = FlangeEdge::ALL_CCW[(idx + 3) % 4];
    let next_edge = FlangeEdge::ALL_CCW[(idx + 1) % 4];

    let mut s_lo = 0.0_f64;
    let mut s_hi = frame.length;
    for f in &resolved {
        let clearance = f.bend.outside_setback_mm + part.thickness_mm;
        if f.edge == prev_edge {
            s_lo = s_lo.max(clearance);
        }
        if f.edge == next_edge {
            s_hi = s_hi.min(frame.length - clearance);
        }
    }
    if s_hi <= s_lo + 1.0 {
        (0.0, frame.length)
    } else {
        (s_lo, s_hi)
    }
}

/// Appends open 2D hem cross-section segments starting at `[0.0, 0.0]` and ending at `[0.0, t]`.
fn push_hem_cross_section(
    segs: &mut Vec<ProfileSegment2d>,
    t: f64,
    hem: &HemSpec,
) -> Result<(), FeatureError> {
    let r = hem.effective_inner_radius(t)?;
    let l = hem.length_mm;
    match hem.direction {
        BendDirection::Up => {
            let c = [0.0, t + r];
            segs.push(ProfileSegment2d::Arc {
                center: c,
                radius: r + t,
                start_angle: -FRAC_PI_2,
                sweep: PI,
            });
            segs.push(ProfileSegment2d::Line {
                start: [0.0, 2.0 * t + 2.0 * r],
                end: [-l, 2.0 * t + 2.0 * r],
            });
            segs.push(ProfileSegment2d::Line {
                start: [-l, 2.0 * t + 2.0 * r],
                end: [-l, t + 2.0 * r],
            });
            segs.push(ProfileSegment2d::Line {
                start: [-l, t + 2.0 * r],
                end: [0.0, t + 2.0 * r],
            });
            segs.push(ProfileSegment2d::Arc {
                center: c,
                radius: r,
                start_angle: FRAC_PI_2,
                sweep: -PI,
            });
        }
        BendDirection::Down => {
            let c = [0.0, -r];
            segs.push(ProfileSegment2d::Arc {
                center: c,
                radius: r,
                start_angle: FRAC_PI_2,
                sweep: -PI,
            });
            segs.push(ProfileSegment2d::Line {
                start: [0.0, -2.0 * r],
                end: [-l, -2.0 * r],
            });
            segs.push(ProfileSegment2d::Line {
                start: [-l, -2.0 * r],
                end: [-l, -2.0 * r - t],
            });
            segs.push(ProfileSegment2d::Line {
                start: [-l, -2.0 * r - t],
                end: [0.0, -2.0 * r - t],
            });
            segs.push(ProfileSegment2d::Arc {
                center: c,
                radius: r + t,
                start_angle: -FRAC_PI_2,
                sweep: PI,
            });
        }
    }
    Ok(())
}

/// Appends open 2D jog cross-section segments starting at `[0.0, 0.0]` and ending at `[0.0, t]`.
fn push_jog_cross_section(
    segs: &mut Vec<ProfileSegment2d>,
    t: f64,
    jog: &JogSpec,
) -> Result<(), FeatureError> {
    let r = jog.inner_radius_mm.max(0.1 * t);
    let theta = jog.angle_rad;
    let riser = compute_jog_riser(jog, t)?;
    let (sin_t, cos_t) = theta.sin_cos();

    match jog.direction {
        BendDirection::Up => {
            let c1 = [0.0, t + r];
            let p1_out = [(r + t) * sin_t, t + r - (r + t) * cos_t];
            let p1_in = [r * sin_t, t + r - r * cos_t];
            let dir_rise = [cos_t, sin_t];
            let p2_out = [
                p1_out[0] + riser * dir_rise[0],
                p1_out[1] + riser * dir_rise[1],
            ];
            let p2_in = [
                p1_in[0] + riser * dir_rise[0],
                p1_in[1] + riser * dir_rise[1],
            ];
            let n_down = [sin_t, -cos_t];
            let c2 = [p2_out[0] + r * n_down[0], p2_out[1] + r * n_down[1]];
            let p3_out = [c2[0], c2[1] + r];
            let p3_in = [c2[0], c2[1] + r + t];
            let p_tip_out = [p3_out[0] + jog.run_mm, p3_out[1]];
            let p_tip_in = [p3_in[0] + jog.run_mm, p3_in[1]];

            segs.extend([
                ProfileSegment2d::Arc {
                    center: c1,
                    radius: r + t,
                    start_angle: -FRAC_PI_2,
                    sweep: theta,
                },
                ProfileSegment2d::Line {
                    start: p1_out,
                    end: p2_out,
                },
                ProfileSegment2d::Arc {
                    center: c2,
                    radius: r,
                    start_angle: FRAC_PI_2 + theta,
                    sweep: -theta,
                },
                ProfileSegment2d::Line {
                    start: p3_out,
                    end: p_tip_out,
                },
                ProfileSegment2d::Line {
                    start: p_tip_out,
                    end: p_tip_in,
                },
                ProfileSegment2d::Line {
                    start: p_tip_in,
                    end: p3_in,
                },
                ProfileSegment2d::Arc {
                    center: c2,
                    radius: r + t,
                    start_angle: FRAC_PI_2,
                    sweep: theta,
                },
                ProfileSegment2d::Line {
                    start: p2_in,
                    end: p1_in,
                },
                ProfileSegment2d::Arc {
                    center: c1,
                    radius: r,
                    start_angle: -FRAC_PI_2 + theta,
                    sweep: -theta,
                },
            ]);
        }
        BendDirection::Down => {
            let c1 = [0.0, -r];
            let p1_in = [r * sin_t, -r + r * cos_t];
            let p1_out = [(r + t) * sin_t, -r + (r + t) * cos_t];
            let dir_rise = [cos_t, -sin_t];
            let p2_in = [
                p1_in[0] + riser * dir_rise[0],
                p1_in[1] + riser * dir_rise[1],
            ];
            let p2_out = [
                p1_out[0] + riser * dir_rise[0],
                p1_out[1] + riser * dir_rise[1],
            ];
            let n_up = [sin_t, cos_t];
            let c2 = [p2_out[0] + r * n_up[0], p2_out[1] + r * n_up[1]];
            let p3_out = [c2[0], c2[1] - r];
            let p3_in = [c2[0], c2[1] - r - t];
            let p_tip_out = [p3_out[0] + jog.run_mm, p3_out[1]];
            let p_tip_in = [p3_in[0] + jog.run_mm, p3_in[1]];

            segs.extend([
                ProfileSegment2d::Arc {
                    center: c1,
                    radius: r,
                    start_angle: FRAC_PI_2,
                    sweep: -theta,
                },
                ProfileSegment2d::Line {
                    start: p1_in,
                    end: p2_in,
                },
                ProfileSegment2d::Arc {
                    center: c2,
                    radius: r + t,
                    start_angle: -FRAC_PI_2 - theta,
                    sweep: theta,
                },
                ProfileSegment2d::Line {
                    start: p3_in,
                    end: p_tip_in,
                },
                ProfileSegment2d::Line {
                    start: p_tip_in,
                    end: p_tip_out,
                },
                ProfileSegment2d::Line {
                    start: p_tip_out,
                    end: p3_out,
                },
                ProfileSegment2d::Arc {
                    center: c2,
                    radius: r,
                    start_angle: -FRAC_PI_2,
                    sweep: -theta,
                },
                ProfileSegment2d::Line {
                    start: p2_out,
                    end: p1_out,
                },
                ProfileSegment2d::Arc {
                    center: c1,
                    radius: r + t,
                    start_angle: FRAC_PI_2 - theta,
                    sweep: theta,
                },
            ]);
        }
    }
    Ok(())
}
