//! Sheet Metal v2: parallel-face thickness recognition, chained multi-stage flanges,
//! contour flanges with automatic bend radii, and unbend-cut-rebend across bend zones.

use std::f64::consts::PI;

use cadr::brep::{
    BooleanOp, EvolutionHistory, ExtrudeConfig, HoleKind, HoleSpec, OriginFeature, Profile2d,
    ProfileLoop2d, ProfileSegment2d,
};
use serde::{Deserialize, Serialize};

use crate::error::FeatureError;
use crate::kernel::{KernelSolid, kernel_boolean, kernel_extrude, kernel_hole};
use crate::sheet_metal::bend_table::{BendAllowanceModel, BendCalculation, compute_bend};
use crate::sheet_metal::flange::{BendDirection, FlangeEdge};
use crate::sheet_metal::relief::ReliefKind;
use crate::sheet_metal::unfold::{BendLine2d, FlatPattern};

const GEOM_TOL: f64 = 1e-6;
const ZERO_RADIUS_TOL: f64 = 1e-9;

/// Recognizes uniform sheet-metal wall thickness from opposing parallel planar faces
/// (corroborated by concentric cylindrical bend faces) on an arbitrary B-Rep solid.
///
/// Returns `None` when the solid contains no opposing overlapping parallel planar walls.
pub fn recognize_sheet_metal_thickness(solid: &KernelSolid) -> Option<f64> {
    struct PlanarFaceData {
        origin: [f64; 3],
        normal: [f64; 3],
        verts: Vec<[f64; 3]>,
    }

    let mut planes: Vec<PlanarFaceData> = Vec::new();
    let mut cyls = Vec::new();

    for fid in solid.face_ids() {
        if let Ok((origin, normal)) = solid.face_plane_info(fid) {
            let mut verts = Vec::new();
            if let Ok(edges) = solid.face_edge_ids(fid) {
                for eid in edges {
                    if let Some(edge) = solid.model.edges.get(eid) {
                        if let Some(v) = solid.model.vertices.get(edge.start) {
                            verts.push(v.point);
                        }
                        if let Some(v) = solid.model.vertices.get(edge.end) {
                            verts.push(v.point);
                        }
                    }
                }
            }
            if verts.len() >= 3 {
                planes.push(PlanarFaceData {
                    origin,
                    normal,
                    verts,
                });
            }
        } else if let Ok(cinfo) = solid.face_cylinder_info(fid) {
            cyls.push(cinfo);
        }
    }

    if planes.len() < 2 {
        return None;
    }

    // For each planar face, find the minimum positive distance to an anti-parallel
    // planar face whose 2D projection overlaps it in the shared plane.
    let mut candidates: Vec<(f64, f64)> = Vec::new();
    for i in 0..planes.len() {
        let fi = &planes[i];
        let (u_ax, v_ax) = ortho_basis(fi.normal);
        let (ui_min, ui_max, vi_min, vi_max) = project_bbox(&fi.verts, fi.origin, u_ax, v_ax);
        let mut best: Option<(f64, f64)> = None;

        for (j, fj) in planes.iter().enumerate() {
            if i == j {
                continue;
            }
            let ndot = dot3(fi.normal, fj.normal);
            if ndot > -1.0 + 1e-3 {
                continue;
            }
            let d = dot3(sub3(fi.origin, fj.origin), fi.normal);
            if !d.is_finite() || d <= GEOM_TOL {
                continue;
            }
            let (uj_min, uj_max, vj_min, vj_max) = project_bbox(&fj.verts, fi.origin, u_ax, v_ax);
            let ov_u = (ui_max.min(uj_max) - ui_min.max(uj_min)).max(0.0);
            let ov_v = (vi_max.min(vj_max) - vi_min.max(vj_min)).max(0.0);
            let ov_area = ov_u * ov_v;
            if ov_area <= 1e-4 {
                continue;
            }
            if best.is_none_or(|(best_d, _)| d < best_d) {
                best = Some((d, ov_area));
            }
        }

        if let Some(pair) = best {
            candidates.push(pair);
        }
    }

    // Corroborate with concentric cylindrical bend face pairs (|r_out - r_in| = t).
    for i in 0..cyls.len() {
        for j in (i + 1)..cyls.len() {
            let a = cyls[i];
            let b = cyls[j];
            if a.is_exterior_boss == b.is_exterior_boss {
                continue;
            }
            if dot3(a.axis, b.axis).abs() < 1.0 - 1e-3 {
                continue;
            }
            let delta = sub3(a.origin, b.origin);
            let axial = dot3(delta, a.axis);
            let radial_sq = dot3(delta, delta) - axial * axial;
            if radial_sq.max(0.0).sqrt() > 1e-2 {
                continue;
            }
            let dt = (a.radius - b.radius).abs();
            if dt > GEOM_TOL {
                let span = (a.s_max - a.s_min).min(b.s_max - b.s_min).max(1.0);
                let weight = span * a.radius.min(b.radius).max(1.0);
                candidates.push((dt, weight));
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }

    // Cluster candidate thicknesses within 1% (or 1e-3 mm) and pick the highest-area cluster.
    let mut clusters: Vec<(f64, f64)> = Vec::new(); // (weighted_sum, total_weight)
    for (d, w) in candidates {
        let mut merged = false;
        for (w_sum, tot_w) in &mut clusters {
            let mean = *w_sum / *tot_w;
            let tol = (0.01 * mean).max(1e-3);
            if (d - mean).abs() <= tol {
                *w_sum += d * w;
                *tot_w += w;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((d * w, w));
        }
    }

    clusters
        .into_iter()
        .max_by(|(ws_a, w_a), (ws_b, w_b)| {
            w_a.total_cmp(w_b)
                .then_with(|| (*ws_b / *w_b).total_cmp(&(*ws_a / *w_a)))
        })
        .map(|(ws, w)| ws / w)
}

/// Parametric specification for a chained flange attached to the free edge of an existing flange.
///
/// Supports multi-stage sheet-metal profiles such as Z-brackets (`Up` then `Down`),
/// C-channels (`Up` then `Up`), and hat channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChainedFlangeSpec {
    /// Unique flange identifier (`> 0`).
    pub id: u32,
    /// Identifier of the parent flange (`0` attaches directly to the stationary base tab's free edge,
    /// or the `id` of an earlier [`ChainedFlangeSpec`]).
    pub parent_flange_id: u32,
    /// Outside mold line leg length of this chained flange in millimeters (`> 0`).
    pub length_mm: f64,
    /// Bend sweep angle in radians (`0 < angle_rad < PI`).
    pub angle_rad: f64,
    /// Inside bend radius in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Fold direction relative to the parent flange's `+normal` side (`Up` = CCW, `Down` = CW).
    pub direction: BendDirection,
    /// Corner or transition relief kind.
    pub relief: ReliefKind,
}

/// Multi-stage sheet-metal part consisting of a stationary base tab and a chain of
/// sequential flanges attached along one primary edge (Z-brackets, C-channels, hat channels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainedSheetMetalPart {
    /// Human-readable part name.
    pub name: String,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Stationary base tab outside mold line length along `+X` in millimeters (`> 0`).
    pub base_length_mm: f64,
    /// Extruded width along `+Y` (bend axis direction) in millimeters (`> 0`).
    pub width_mm: f64,
    /// Primary edge on the base tab where the first chained flange attaches (`Right` by default).
    pub attach_edge: FlangeEdge,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
    /// Ordered chained flanges (`parent_flange_id == 0` attaches to base tab).
    pub chained_flanges: Vec<ChainedFlangeSpec>,
}

/// Extruded multi-segment bent profile with automatic bend radii at every interior corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourFlangeSpec {
    /// Human-readable contour flange name.
    pub name: String,
    /// Ordered 2D outside-mold-line polyline vertices `[x, z]` in millimeters (`>= 2` points).
    pub profile_points_mm: Vec<[f64; 2]>,
    /// Uniform sheet thickness in millimeters (`> 0`).
    pub thickness_mm: f64,
    /// Automatic inside bend radius applied at every interior polyline corner in millimeters (`>= 0`).
    pub inner_radius_mm: f64,
    /// Extruded flange width perpendicular to the 2D profile plane in millimeters (`> 0`).
    pub extrude_width_mm: f64,
    /// Bend allowance / bend deduction calculation model.
    pub allowance: BendAllowanceModel,
}

/// 2D cutout applied in flat-pattern `(s, w)` coordinates during [`UnbendCutRebendSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SheetCutout2d {
    /// Axis-aligned rectangular slot/cutout `[s_min, s_min + s_len] x [w_min, w_min + w_len]`.
    Rect {
        /// Minimum developed neutral-axis coordinate `s` in millimeters.
        s_min_mm: f64,
        /// Cutout length along the developed neutral axis `s` in millimeters (`> 0`).
        s_len_mm: f64,
        /// Minimum width coordinate `w` along the bend axis in millimeters.
        w_min_mm: f64,
        /// Cutout width along the bend axis in millimeters (`> 0`).
        w_len_mm: f64,
    },
    /// Circular hole centered at `(s_mm, w_mm)` with `radius_mm`.
    Circle {
        /// Developed neutral-axis center coordinate `s` in millimeters.
        s_mm: f64,
        /// Width center coordinate `w` along the bend axis in millimeters.
        w_mm: f64,
        /// Hole radius in millimeters (`> 0`).
        radius_mm: f64,
    },
}

/// Specification for unbending a bent sheet-metal part, applying 2D cutouts across bend zones,
/// and rebending back into a manifold 3D B-Rep solid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnbendCutRebendSpec {
    /// Source bent multi-stage sheet-metal part.
    pub part: ChainedSheetMetalPart,
    /// 2D cutouts applied in flat developed `(s, w)` coordinates (may cross any bend zone).
    pub cutouts: Vec<SheetCutout2d>,
}

/// One bend zone's exact neutral-axis interval `[s_start_mm, s_end_mm]` in an unbent sheet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BendZoneSpan {
    /// Flange identifier associated with this bend.
    pub flange_id: u32,
    /// Start of the bend zone along the developed neutral axis `s` in millimeters.
    pub s_start_mm: f64,
    /// End of the bend zone along the developed neutral axis `s` in millimeters (`s_start + BA`).
    pub s_end_mm: f64,
    /// Exact analytical bend calculation (`BA`, `OSSB`, `BD`, effective `K`).
    pub bend: BendCalculation,
    /// Bend sweep angle in radians.
    pub angle_rad: f64,
    /// Inside bend radius in millimeters.
    pub inner_radius_mm: f64,
    /// Fold direction (`Up` or `Down`).
    pub direction: BendDirection,
}

/// Intermediate flat state returned by [`unbend_sheet_metal`].
#[derive(Debug, Clone)]
pub struct UnbentSheetState {
    /// Source bent part specification.
    pub part: ChainedSheetMetalPart,
    /// Unbent flat 3D B-Rep plate solid (length `developed_length_mm`, width `width_mm`, thickness `thickness_mm`).
    pub flat_solid: KernelSolid,
    /// Unfolded true-arc flat pattern with bend centerlines and any applied cutouts.
    pub flat_pattern: FlatPattern,
    /// Exact developed neutral-axis length in millimeters.
    pub developed_length_mm: f64,
    /// Exact neutral-axis intervals for every bend zone.
    pub bend_zones: Vec<BendZoneSpan>,
    /// Cutouts applied in flat coordinates prior to rebending.
    pub applied_cutouts: Vec<SheetCutout2d>,
}

/// Complete result returned by [`rebend_sheet_metal`] and [`eval_unbend_cut_rebend`].
#[derive(Debug, Clone)]
pub struct RebentSheetResult {
    /// Final manifold 3D rebent B-Rep solid with all cutouts applied.
    pub solid: KernelSolid,
    /// Evolution history for the rebent solid.
    pub history: EvolutionHistory,
    /// Exact flat pattern with bend lines and cutouts preserved.
    pub flat_pattern: FlatPattern,
    /// Exact developed neutral-axis length in millimeters.
    pub developed_length_mm: f64,
    /// Bend zone spans used during unbend/rebend.
    pub bend_zones: Vec<BendZoneSpan>,
}

#[derive(Debug, Clone, Copy)]
struct StripBend {
    flange_id: u32,
    angle_rad: f64,
    inner_radius_mm: f64,
    direction: BendDirection,
    calc: BendCalculation,
}

#[derive(Debug, Clone)]
struct BentStripChain {
    thickness_mm: f64,
    width_mm: f64,
    straight_legs_mm: Vec<f64>,
    bends: Vec<StripBend>,
    developed_length_mm: f64,
    bend_zones: Vec<BendZoneSpan>,
}

impl BentStripChain {
    fn from_chained_part(part: &ChainedSheetMetalPart) -> Result<Self, FeatureError> {
        if !part.thickness_mm.is_finite() || part.thickness_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "thickness_mm must be finite and positive, got {}",
                part.thickness_mm
            )));
        }
        if !part.base_length_mm.is_finite() || part.base_length_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "base_length_mm must be finite and positive, got {}",
                part.base_length_mm
            )));
        }
        if !part.width_mm.is_finite() || part.width_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "width_mm must be finite and positive, got {}",
                part.width_mm
            )));
        }

        // Order chained flanges by parent linkage starting from parent_flange_id == 0.
        let mut ordered = Vec::with_capacity(part.chained_flanges.len());
        let mut expected_parent = 0u32;
        let mut used = vec![false; part.chained_flanges.len()];
        for _ in 0..part.chained_flanges.len() {
            let mut found = None;
            for (idx, fl) in part.chained_flanges.iter().enumerate() {
                if !used[idx] && fl.parent_flange_id == expected_parent {
                    found = Some((idx, *fl));
                    break;
                }
            }
            let Some((idx, fl)) = found else {
                return Err(FeatureError::InvalidParameter(format!(
                    "chained_flanges missing child for parent_flange_id {expected_parent}"
                )));
            };
            used[idx] = true;
            expected_parent = fl.id;
            ordered.push(fl);
        }

        let mut leg_oml = Vec::with_capacity(ordered.len() + 1);
        leg_oml.push(part.base_length_mm);
        let mut bends = Vec::with_capacity(ordered.len());
        for fl in &ordered {
            if !fl.length_mm.is_finite() || fl.length_mm <= 0.0 {
                return Err(FeatureError::InvalidParameter(format!(
                    "chained flange {} length_mm must be finite and positive, got {}",
                    fl.id, fl.length_mm
                )));
            }
            let calc = compute_bend(
                &part.allowance,
                part.thickness_mm,
                fl.inner_radius_mm,
                fl.angle_rad,
            )?;
            leg_oml.push(fl.length_mm);
            bends.push(StripBend {
                flange_id: fl.id,
                angle_rad: fl.angle_rad,
                inner_radius_mm: fl.inner_radius_mm,
                direction: fl.direction,
                calc,
            });
        }

        Self::from_oml_legs_and_bends(part.thickness_mm, part.width_mm, &leg_oml, bends)
    }

    fn from_contour(spec: &ContourFlangeSpec) -> Result<Self, FeatureError> {
        if !spec.thickness_mm.is_finite() || spec.thickness_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "contour thickness_mm must be finite and positive, got {}",
                spec.thickness_mm
            )));
        }
        if !spec.extrude_width_mm.is_finite() || spec.extrude_width_mm <= 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "contour extrude_width_mm must be finite and positive, got {}",
                spec.extrude_width_mm
            )));
        }
        if !spec.inner_radius_mm.is_finite() || spec.inner_radius_mm < 0.0 {
            return Err(FeatureError::InvalidParameter(format!(
                "contour inner_radius_mm must be finite and non-negative, got {}",
                spec.inner_radius_mm
            )));
        }
        if spec.profile_points_mm.len() < 2 {
            return Err(FeatureError::InvalidParameter(format!(
                "contour profile_points_mm requires at least 2 points, got {}",
                spec.profile_points_mm.len()
            )));
        }

        let n_seg = spec.profile_points_mm.len() - 1;
        let mut leg_oml = Vec::with_capacity(n_seg);
        let mut seg_dirs = Vec::with_capacity(n_seg);
        for i in 0..n_seg {
            let a = spec.profile_points_mm[i];
            let b = spec.profile_points_mm[i + 1];
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let len = dx.hypot(dz);
            if !len.is_finite() || len <= GEOM_TOL {
                return Err(FeatureError::InvalidParameter(format!(
                    "contour segment {i} has degenerate length {len}"
                )));
            }
            leg_oml.push(len);
            seg_dirs.push([dx / len, dz / len]);
        }

        let mut bends = Vec::with_capacity(n_seg.saturating_sub(1));
        for i in 0..n_seg.saturating_sub(1) {
            let u0 = seg_dirs[i];
            let u1 = seg_dirs[i + 1];
            let d = (u0[0] * u1[0] + u0[1] * u1[1]).clamp(-1.0, 1.0);
            let c = u0[0] * u1[1] - u0[1] * u1[0];
            let angle_rad = c.abs().atan2(d);
            if angle_rad <= 1e-6 || angle_rad >= PI - 1e-6 {
                return Err(FeatureError::InvalidParameter(format!(
                    "contour bend corner {} has invalid turn angle {:.4} rad",
                    i + 1,
                    angle_rad
                )));
            }
            let direction = if c >= 0.0 {
                BendDirection::Up
            } else {
                BendDirection::Down
            };
            let calc = compute_bend(
                &spec.allowance,
                spec.thickness_mm,
                spec.inner_radius_mm,
                angle_rad,
            )?;
            bends.push(StripBend {
                flange_id: (i + 1) as u32,
                angle_rad,
                inner_radius_mm: spec.inner_radius_mm,
                direction,
                calc,
            });
        }

        Self::from_oml_legs_and_bends(spec.thickness_mm, spec.extrude_width_mm, &leg_oml, bends)
    }

    fn from_oml_legs_and_bends(
        thickness_mm: f64,
        width_mm: f64,
        leg_oml: &[f64],
        bends: Vec<StripBend>,
    ) -> Result<Self, FeatureError> {
        let mut straight_legs_mm = Vec::with_capacity(leg_oml.len());
        let mut bend_zones = Vec::with_capacity(bends.len());
        let mut s_cursor = 0.0_f64;

        for (k, &oml) in leg_oml.iter().enumerate() {
            let ossb_prev = if k > 0 {
                bends[k - 1].calc.outside_setback_mm
            } else {
                0.0
            };
            let ossb_next = if k < bends.len() {
                bends[k].calc.outside_setback_mm
            } else {
                0.0
            };
            let straight = oml - ossb_prev - ossb_next;
            if straight <= GEOM_TOL {
                return Err(FeatureError::InvalidParameter(format!(
                    "sheet leg {k} OML length ({oml:.3} mm) is too short for adjacent bend setbacks ({:.3} mm)",
                    ossb_prev + ossb_next
                )));
            }
            straight_legs_mm.push(straight);
            s_cursor += straight;

            if k < bends.len() {
                let b = bends[k];
                let s_start = s_cursor;
                let s_end = s_start + b.calc.bend_allowance_mm;
                bend_zones.push(BendZoneSpan {
                    flange_id: b.flange_id,
                    s_start_mm: s_start,
                    s_end_mm: s_end,
                    bend: b.calc,
                    angle_rad: b.angle_rad,
                    inner_radius_mm: b.inner_radius_mm,
                    direction: b.direction,
                });
                s_cursor = s_end;
            }
        }

        Ok(Self {
            thickness_mm,
            width_mm,
            straight_legs_mm,
            bends,
            developed_length_mm: s_cursor,
            bend_zones,
        })
    }

    /// Builds a closed 2D bent-strip cross-section over developed neutral-axis interval
    /// `[s_lo, s_hi]`, optionally expanded radially outward/inward by `radial_pad_mm`.
    fn build_strip_profile_xz(
        &self,
        s_lo: f64,
        s_hi: f64,
        radial_pad_mm: f64,
    ) -> Result<Profile2d, FeatureError> {
        if s_hi <= s_lo + GEOM_TOL {
            return Err(FeatureError::InvalidParameter(format!(
                "strip interval [{s_lo}, {s_hi}] must be non-empty"
            )));
        }

        let t = self.thickness_mm;
        let pad = radial_pad_mm;
        let mut p_bot = [0.0_f64, -pad];
        let mut p_top = [0.0_f64, t + pad];
        let mut tan = [1.0_f64, 0.0_f64];
        let mut norm = [0.0_f64, 1.0_f64];

        let mut bot_segs: Vec<ProfileSegment2d> = Vec::new();
        let mut top_segs: Vec<ProfileSegment2d> = Vec::new();
        let mut start_pair: Option<([f64; 2], [f64; 2])> = None;
        let mut end_pair: Option<([f64; 2], [f64; 2])> = None;

        let mut s_cur = 0.0_f64;
        for (k, &leg_len) in self.straight_legs_mm.iter().enumerate() {
            let seg_s0 = s_cur;
            let seg_s1 = s_cur + leg_len;

            let ov0 = seg_s0.max(s_lo);
            let ov1 = seg_s1.min(s_hi);
            if ov1 > ov0 + GEOM_TOL {
                let d0 = ov0 - seg_s0;
                let d1 = ov1 - seg_s0;
                let b0 = [p_bot[0] + d0 * tan[0], p_bot[1] + d0 * tan[1]];
                let b1 = [p_bot[0] + d1 * tan[0], p_bot[1] + d1 * tan[1]];
                let t0 = [p_top[0] + d0 * tan[0], p_top[1] + d0 * tan[1]];
                let t1 = [p_top[0] + d1 * tan[0], p_top[1] + d1 * tan[1]];
                if start_pair.is_none() {
                    start_pair = Some((b0, t0));
                }
                bot_segs.push(ProfileSegment2d::Line { start: b0, end: b1 });
                top_segs.push(ProfileSegment2d::Line { start: t0, end: t1 });
                end_pair = Some((b1, t1));
            }

            p_bot = [p_bot[0] + leg_len * tan[0], p_bot[1] + leg_len * tan[1]];
            p_top = [p_top[0] + leg_len * tan[0], p_top[1] + leg_len * tan[1]];
            s_cur = seg_s1;

            if k < self.bends.len() {
                let b = self.bends[k];
                let ba = b.calc.bend_allowance_mm;
                let bend_s0 = s_cur;
                let bend_s1 = s_cur + ba;

                let ov0 = bend_s0.max(s_lo);
                let ov1 = bend_s1.min(s_hi);

                match b.direction {
                    BendDirection::Up => {
                        // Bend center lies along +norm from the nominal inner (top) face.
                        let r_in = b.inner_radius_mm;
                        let r_top = (r_in - pad).max(0.0);
                        let r_bot = r_in + t + pad;
                        let center = [
                            p_top[0] + (r_in - pad) * norm[0],
                            p_top[1] + (r_in - pad) * norm[1],
                        ];
                        let a0 = (-norm[1]).atan2(-norm[0]);
                        if ov1 > ov0 + GEOM_TOL {
                            let f0 = (ov0 - bend_s0) / ba;
                            let f1 = (ov1 - bend_s0) / ba;
                            let ang0 = a0 + f0 * b.angle_rad;
                            let sweep = (f1 - f0) * b.angle_rad;
                            let ang1 = ang0 + sweep;
                            let b0 = [
                                center[0] + r_bot * ang0.cos(),
                                center[1] + r_bot * ang0.sin(),
                            ];
                            let b1 = [
                                center[0] + r_bot * ang1.cos(),
                                center[1] + r_bot * ang1.sin(),
                            ];
                            let t0 = [
                                center[0] + r_top * ang0.cos(),
                                center[1] + r_top * ang0.sin(),
                            ];
                            let t1 = [
                                center[0] + r_top * ang1.cos(),
                                center[1] + r_top * ang1.sin(),
                            ];
                            if start_pair.is_none() {
                                start_pair = Some((b0, t0));
                            }
                            bot_segs.push(ProfileSegment2d::Arc {
                                center,
                                radius: r_bot,
                                start_angle: ang0,
                                sweep,
                            });
                            if r_top > ZERO_RADIUS_TOL {
                                top_segs.push(ProfileSegment2d::Arc {
                                    center,
                                    radius: r_top,
                                    start_angle: ang0,
                                    sweep,
                                });
                            }
                            end_pair = Some((b1, t1));
                        }
                        let a_end = a0 + b.angle_rad;
                        p_bot = [
                            center[0] + r_bot * a_end.cos(),
                            center[1] + r_bot * a_end.sin(),
                        ];
                        p_top = [
                            center[0] + r_top * a_end.cos(),
                            center[1] + r_top * a_end.sin(),
                        ];
                        tan = rotate2(tan, b.angle_rad);
                        norm = [-tan[1], tan[0]];
                    }
                    BendDirection::Down => {
                        // Bend center lies along -norm from the nominal inner (bot) face.
                        let r_in = b.inner_radius_mm;
                        let r_bot = (r_in - pad).max(0.0);
                        let r_top = r_in + t + pad;
                        let center = [
                            p_bot[0] - (r_in - pad) * norm[0],
                            p_bot[1] - (r_in - pad) * norm[1],
                        ];
                        let a0 = norm[1].atan2(norm[0]);
                        if ov1 > ov0 + GEOM_TOL {
                            let f0 = (ov0 - bend_s0) / ba;
                            let f1 = (ov1 - bend_s0) / ba;
                            let ang0 = a0 - f0 * b.angle_rad;
                            let sweep = -(f1 - f0) * b.angle_rad;
                            let ang1 = ang0 + sweep;
                            let b0 = [
                                center[0] + r_bot * ang0.cos(),
                                center[1] + r_bot * ang0.sin(),
                            ];
                            let b1 = [
                                center[0] + r_bot * ang1.cos(),
                                center[1] + r_bot * ang1.sin(),
                            ];
                            let t0 = [
                                center[0] + r_top * ang0.cos(),
                                center[1] + r_top * ang0.sin(),
                            ];
                            let t1 = [
                                center[0] + r_top * ang1.cos(),
                                center[1] + r_top * ang1.sin(),
                            ];
                            if start_pair.is_none() {
                                start_pair = Some((b0, t0));
                            }
                            if r_bot > ZERO_RADIUS_TOL {
                                bot_segs.push(ProfileSegment2d::Arc {
                                    center,
                                    radius: r_bot,
                                    start_angle: ang0,
                                    sweep,
                                });
                            }
                            top_segs.push(ProfileSegment2d::Arc {
                                center,
                                radius: r_top,
                                start_angle: ang0,
                                sweep,
                            });
                            end_pair = Some((b1, t1));
                        }
                        let a_end = a0 - b.angle_rad;
                        p_bot = [
                            center[0] + r_bot * a_end.cos(),
                            center[1] + r_bot * a_end.sin(),
                        ];
                        p_top = [
                            center[0] + r_top * a_end.cos(),
                            center[1] + r_top * a_end.sin(),
                        ];
                        tan = rotate2(tan, -b.angle_rad);
                        norm = [-tan[1], tan[0]];
                    }
                }
                s_cur = bend_s1;
            }
        }

        let (Some((b_start, t_start)), Some((b_end, t_end))) = (start_pair, end_pair) else {
            return Err(FeatureError::InvalidParameter(
                "bent strip interval produced empty profile".to_string(),
            ));
        };

        let mut loop_segs = Vec::with_capacity(bot_segs.len() + top_segs.len() + 2);
        loop_segs.extend(bot_segs);
        loop_segs.push(ProfileSegment2d::Line {
            start: b_end,
            end: t_end,
        });
        for seg in top_segs.into_iter().rev() {
            loop_segs.push(reverse_seg(seg));
        }
        loop_segs.push(ProfileSegment2d::Line {
            start: t_start,
            end: b_start,
        });

        let outer = ProfileLoop2d::from_segments(loop_segs)?;
        // Profile lies in XZ plane (u = +X, v = +Z, plane_normal = u x v = -Y).
        // Shift origin to y = width_mm so extruding along +plane_normal (-Y) by width_mm spans y in [0, width_mm].
        Ok(Profile2d::new(
            [0.0, self.width_mm, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            outer,
            Vec::new(),
        )?)
    }

    fn build_flat_pattern(&self, cutouts: &[SheetCutout2d]) -> Result<FlatPattern, FeatureError> {
        let len = self.developed_length_mm;
        let wid = self.width_mm;
        let outer = ProfileLoop2d::polygon(&[[0.0, 0.0], [len, 0.0], [len, wid], [0.0, wid]])?;

        let mut holes = Vec::with_capacity(cutouts.len());
        for &cut in cutouts {
            match cut {
                SheetCutout2d::Rect {
                    s_min_mm,
                    s_len_mm,
                    w_min_mm,
                    w_len_mm,
                } => {
                    validate_rect_cutout(s_min_mm, s_len_mm, w_min_mm, w_len_mm, len, wid)?;
                    holes.push(ProfileLoop2d::polygon(&[
                        [s_min_mm, w_min_mm],
                        [s_min_mm + s_len_mm, w_min_mm],
                        [s_min_mm + s_len_mm, w_min_mm + w_len_mm],
                        [s_min_mm, w_min_mm + w_len_mm],
                    ])?);
                }
                SheetCutout2d::Circle {
                    s_mm,
                    w_mm,
                    radius_mm,
                } => {
                    validate_circle_cutout(s_mm, w_mm, radius_mm, len, wid)?;
                    holes.push(ProfileLoop2d::circle([s_mm, w_mm], radius_mm)?);
                }
            }
        }

        let profile = Profile2d::xy(outer, holes)?;
        let mut total_cut_length_mm = 0.0_f64;
        for seg in &profile.outer.segments {
            total_cut_length_mm += seg.length()?;
        }
        for h in &profile.holes {
            for seg in &h.segments {
                total_cut_length_mm += seg.length()?;
            }
        }

        let bend_lines: Vec<BendLine2d> = self
            .bend_zones
            .iter()
            .enumerate()
            .map(|(order, bz)| {
                let s_mid = 0.5 * (bz.s_start_mm + bz.s_end_mm);
                BendLine2d {
                    flange_id: bz.flange_id,
                    start: [s_mid, 0.0],
                    end: [s_mid, wid],
                    direction: bz.direction,
                    angle_deg: bz.angle_rad.to_degrees(),
                    inner_radius_mm: bz.inner_radius_mm,
                    bend_allowance_mm: bz.bend.bend_allowance_mm,
                    bend_deduction_mm: bz.bend.bend_deduction_mm,
                    k_factor: bz.bend.effective_k_factor,
                    order,
                }
            })
            .collect();

        Ok(FlatPattern {
            profile,
            bend_lines,
            bounding_rect_mm: [len, wid],
            total_cut_length_mm,
            relief_warnings: Vec::new(),
        })
    }

    /// Evaluates the 3D position and outward `+normal` of a point `(s, w)` on the neutral surface.
    fn eval_neutral_frame_at(&self, s: f64, w: f64) -> ([f64; 3], [f64; 3]) {
        let t = self.thickness_mm;
        let mut p_bot = [0.0_f64, 0.0_f64];
        let mut p_top = [0.0_f64, t];
        let mut tan = [1.0_f64, 0.0_f64];
        let mut norm = [0.0_f64, 1.0_f64];
        let mut s_cur = 0.0_f64;

        for (k, &leg_len) in self.straight_legs_mm.iter().enumerate() {
            if s <= s_cur + leg_len + GEOM_TOL || k == self.bends.len() {
                let d = (s - s_cur).clamp(0.0, leg_len);
                let mx = 0.5 * (p_bot[0] + p_top[0]) + d * tan[0];
                let mz = 0.5 * (p_bot[1] + p_top[1]) + d * tan[1];
                return ([mx, w, mz], [norm[0], 0.0, norm[1]]);
            }
            p_bot = [p_bot[0] + leg_len * tan[0], p_bot[1] + leg_len * tan[1]];
            p_top = [p_top[0] + leg_len * tan[0], p_top[1] + leg_len * tan[1]];
            s_cur += leg_len;

            let b = self.bends[k];
            let ba = b.calc.bend_allowance_mm;
            let r_in = b.inner_radius_mm;
            match b.direction {
                BendDirection::Up => {
                    let center = [p_top[0] + r_in * norm[0], p_top[1] + r_in * norm[1]];
                    let a0 = (-norm[1]).atan2(-norm[0]);
                    if s <= s_cur + ba + GEOM_TOL {
                        let frac = ((s - s_cur) / ba).clamp(0.0, 1.0);
                        let ang = a0 + frac * b.angle_rad;
                        let r_mid = r_in + 0.5 * t;
                        let mx = center[0] + r_mid * ang.cos();
                        let mz = center[1] + r_mid * ang.sin();
                        let n_loc = [-ang.cos(), -ang.sin()];
                        return ([mx, w, mz], [n_loc[0], 0.0, n_loc[1]]);
                    }
                    let a_end = a0 + b.angle_rad;
                    p_bot = [
                        center[0] + (r_in + t) * a_end.cos(),
                        center[1] + (r_in + t) * a_end.sin(),
                    ];
                    p_top = [
                        center[0] + r_in * a_end.cos(),
                        center[1] + r_in * a_end.sin(),
                    ];
                    tan = rotate2(tan, b.angle_rad);
                    norm = [-tan[1], tan[0]];
                }
                BendDirection::Down => {
                    let center = [p_bot[0] - r_in * norm[0], p_bot[1] - r_in * norm[1]];
                    let a0 = norm[1].atan2(norm[0]);
                    if s <= s_cur + ba + GEOM_TOL {
                        let frac = ((s - s_cur) / ba).clamp(0.0, 1.0);
                        let ang = a0 - frac * b.angle_rad;
                        let r_mid = r_in + 0.5 * t;
                        let mx = center[0] + r_mid * ang.cos();
                        let mz = center[1] + r_mid * ang.sin();
                        let n_loc = [ang.cos(), ang.sin()];
                        return ([mx, w, mz], [n_loc[0], 0.0, n_loc[1]]);
                    }
                    let a_end = a0 - b.angle_rad;
                    p_bot = [
                        center[0] + r_in * a_end.cos(),
                        center[1] + r_in * a_end.sin(),
                    ];
                    p_top = [
                        center[0] + (r_in + t) * a_end.cos(),
                        center[1] + (r_in + t) * a_end.sin(),
                    ];
                    tan = rotate2(tan, -b.angle_rad);
                    norm = [-tan[1], tan[0]];
                }
            }
            s_cur += ba;
        }

        let mx = 0.5 * (p_bot[0] + p_top[0]);
        let mz = 0.5 * (p_bot[1] + p_top[1]);
        ([mx, w, mz], [norm[0], 0.0, norm[1]])
    }
}

/// Builds a watertight manifold 3D B-Rep solid for a multi-stage [`ChainedSheetMetalPart`].
pub fn build_chained_sheet_metal_solid(
    part: &ChainedSheetMetalPart,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let chain = BentStripChain::from_chained_part(part)?;
    let profile = chain.build_strip_profile_xz(0.0, chain.developed_length_mm, 0.0)?;
    kernel_extrude(&profile, ExtrudeConfig::new(chain.width_mm, false, origin))
}

/// Unfolds a multi-stage [`ChainedSheetMetalPart`] into an exact true-arc [`FlatPattern`].
pub fn unfold_chained_sheet_metal(
    part: &ChainedSheetMetalPart,
) -> Result<FlatPattern, FeatureError> {
    let chain = BentStripChain::from_chained_part(part)?;
    chain.build_flat_pattern(&[])
}

/// Builds a watertight manifold 3D B-Rep solid for a [`ContourFlangeSpec`].
pub fn build_contour_flange_solid(
    spec: &ContourFlangeSpec,
    origin: OriginFeature,
) -> Result<(KernelSolid, EvolutionHistory), FeatureError> {
    let chain = BentStripChain::from_contour(spec)?;
    let profile = chain.build_strip_profile_xz(0.0, chain.developed_length_mm, 0.0)?;
    kernel_extrude(&profile, ExtrudeConfig::new(chain.width_mm, false, origin))
}

/// Unfolds a [`ContourFlangeSpec`] into an exact true-arc [`FlatPattern`].
pub fn unfold_contour_flange(spec: &ContourFlangeSpec) -> Result<FlatPattern, FeatureError> {
    let chain = BentStripChain::from_contour(spec)?;
    chain.build_flat_pattern(&[])
}

/// Unbends `part` into a flat [`UnbentSheetState`] whose developed length and bend zones
/// match exact analytical bend allowance.
pub fn unbend_sheet_metal(
    part: &ChainedSheetMetalPart,
    origin: OriginFeature,
) -> Result<UnbentSheetState, FeatureError> {
    let chain = BentStripChain::from_chained_part(part)?;
    let flat_pattern = chain.build_flat_pattern(&[])?;
    let (flat_solid, _) = kernel_extrude(
        &flat_pattern.profile,
        ExtrudeConfig::new(part.thickness_mm, false, origin),
    )?;
    Ok(UnbentSheetState {
        part: part.clone(),
        flat_solid,
        flat_pattern,
        developed_length_mm: chain.developed_length_mm,
        bend_zones: chain.bend_zones,
        applied_cutouts: Vec::new(),
    })
}

/// Applies 2D cutouts in developed `(s, w)` coordinates to an [`UnbentSheetState`].
pub fn apply_cutouts_to_unbent_sheet(
    state: &UnbentSheetState,
    cutouts: &[SheetCutout2d],
    origin: OriginFeature,
) -> Result<UnbentSheetState, FeatureError> {
    let chain = BentStripChain::from_chained_part(&state.part)?;
    let mut all_cutouts = state.applied_cutouts.clone();
    all_cutouts.extend_from_slice(cutouts);
    let flat_pattern = chain.build_flat_pattern(&all_cutouts)?;
    let (flat_solid, _) = kernel_extrude(
        &flat_pattern.profile,
        ExtrudeConfig::new(state.part.thickness_mm, false, origin),
    )?;
    Ok(UnbentSheetState {
        part: state.part.clone(),
        flat_solid,
        flat_pattern,
        developed_length_mm: chain.developed_length_mm,
        bend_zones: chain.bend_zones,
        applied_cutouts: all_cutouts,
    })
}

/// Rebends an [`UnbentSheetState`] (preserving all applied 2D cutouts, including cutouts
/// crossing bend zones) back into a manifold 3D B-Rep solid.
pub fn rebend_sheet_metal(
    state: &UnbentSheetState,
    origin: OriginFeature,
) -> Result<RebentSheetResult, FeatureError> {
    let chain = BentStripChain::from_chained_part(&state.part)?;
    let base_profile = chain.build_strip_profile_xz(0.0, chain.developed_length_mm, 0.0)?;
    let (mut solid, mut hist) = kernel_extrude(
        &base_profile,
        ExtrudeConfig::new(chain.width_mm, false, origin),
    )?;

    let radial_pad = (0.5 * chain.thickness_mm).max(0.5);
    for (idx, &cut) in state.applied_cutouts.iter().enumerate() {
        let step_origin = OriginFeature::new(origin.feature_id, origin.step + 1 + idx as u32);
        match cut {
            SheetCutout2d::Rect {
                s_min_mm,
                s_len_mm,
                w_min_mm,
                w_len_mm,
            } => {
                validate_rect_cutout(
                    s_min_mm,
                    s_len_mm,
                    w_min_mm,
                    w_len_mm,
                    chain.developed_length_mm,
                    chain.width_mm,
                )?;
                let mut tool_prof =
                    chain.build_strip_profile_xz(s_min_mm, s_min_mm + s_len_mm, radial_pad)?;
                // Position cutout tool over y in [w_min_mm, w_min_mm + w_len_mm].
                tool_prof.plane_origin[1] = w_min_mm + w_len_mm;
                let (tool_solid, _) =
                    kernel_extrude(&tool_prof, ExtrudeConfig::new(w_len_mm, false, step_origin))?;
                let (next_solid, next_hist) =
                    kernel_boolean(&solid, &tool_solid, BooleanOp::Difference)?;
                solid = next_solid;
                hist = next_hist;
            }
            SheetCutout2d::Circle {
                s_mm,
                w_mm,
                radius_mm,
            } => {
                validate_circle_cutout(
                    s_mm,
                    w_mm,
                    radius_mm,
                    chain.developed_length_mm,
                    chain.width_mm,
                )?;
                let (center3, norm3_vec) = chain.eval_neutral_frame_at(s_mm, w_mm);
                let drill_pad = chain.thickness_mm + 2.0;
                let entry = [
                    center3[0] + drill_pad * norm3_vec[0],
                    center3[1] + drill_pad * norm3_vec[1],
                    center3[2] + drill_pad * norm3_vec[2],
                ];
                let dir = [-norm3_vec[0], -norm3_vec[1], -norm3_vec[2]];
                let hspec = HoleSpec::new(
                    entry,
                    dir,
                    HoleKind::Simple {
                        diameter: 2.0 * radius_mm,
                        depth: Some(2.0 * drill_pad),
                        tip_angle: None,
                    },
                    step_origin,
                );
                let (next_solid, next_hist) = kernel_hole(&solid, hspec)?;
                solid = next_solid;
                hist = next_hist;
            }
        }
    }

    Ok(RebentSheetResult {
        solid,
        history: hist,
        flat_pattern: state.flat_pattern.clone(),
        developed_length_mm: chain.developed_length_mm,
        bend_zones: chain.bend_zones,
    })
}

/// Runs the full `unbend_sheet_metal -> apply_cutouts_to_unbent_sheet -> rebend_sheet_metal`
/// workflow defined by `spec`.
pub fn eval_unbend_cut_rebend(
    spec: &UnbendCutRebendSpec,
    origin: OriginFeature,
) -> Result<RebentSheetResult, FeatureError> {
    let unbent = unbend_sheet_metal(&spec.part, origin)?;
    let cut_state = apply_cutouts_to_unbent_sheet(&unbent, &spec.cutouts, origin)?;
    rebend_sheet_metal(&cut_state, origin)
}

fn validate_rect_cutout(
    s_min: f64,
    s_len: f64,
    w_min: f64,
    w_len: f64,
    total_s: f64,
    total_w: f64,
) -> Result<(), FeatureError> {
    if !s_min.is_finite() || !s_len.is_finite() || !w_min.is_finite() || !w_len.is_finite() {
        return Err(FeatureError::InvalidParameter(
            "rectangular sheet cutout coordinates must be finite".to_string(),
        ));
    }
    if s_len <= GEOM_TOL || w_len <= GEOM_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "rectangular sheet cutout dimensions must be positive, got ({s_len}, {w_len})"
        )));
    }
    if s_min <= GEOM_TOL
        || s_min + s_len >= total_s - GEOM_TOL
        || w_min <= GEOM_TOL
        || w_min + w_len >= total_w - GEOM_TOL
    {
        return Err(FeatureError::InvalidParameter(format!(
            "rectangular sheet cutout [{s_min}, {}] x [{w_min}, {}] must lie strictly inside flat blank [0, {total_s}] x [0, {total_w}]",
            s_min + s_len,
            w_min + w_len
        )));
    }
    Ok(())
}

fn validate_circle_cutout(
    s_c: f64,
    w_c: f64,
    radius: f64,
    total_s: f64,
    total_w: f64,
) -> Result<(), FeatureError> {
    if !s_c.is_finite() || !w_c.is_finite() || !radius.is_finite() || radius <= GEOM_TOL {
        return Err(FeatureError::InvalidParameter(format!(
            "circular sheet cutout parameters invalid: center=({s_c}, {w_c}), r={radius}"
        )));
    }
    if s_c - radius <= GEOM_TOL
        || s_c + radius >= total_s - GEOM_TOL
        || w_c - radius <= GEOM_TOL
        || w_c + radius >= total_w - GEOM_TOL
    {
        return Err(FeatureError::InvalidParameter(format!(
            "circular sheet cutout at ({s_c}, {w_c}) r={radius} lies outside flat blank [0, {total_s}] x [0, {total_w}]"
        )));
    }
    Ok(())
}

fn reverse_seg(seg: ProfileSegment2d) -> ProfileSegment2d {
    match seg {
        ProfileSegment2d::Line { start, end } => ProfileSegment2d::Line {
            start: end,
            end: start,
        },
        ProfileSegment2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => ProfileSegment2d::Arc {
            center,
            radius,
            start_angle: start_angle + sweep,
            sweep: -sweep,
        },
        ProfileSegment2d::Circle {
            center,
            radius,
            ccw,
        } => ProfileSegment2d::Circle {
            center,
            radius,
            ccw: !ccw,
        },
        ProfileSegment2d::Nurbs(nc) => ProfileSegment2d::Nurbs(nc.reverse()),
    }
}

#[inline]
fn rotate2(v: [f64; 2], angle: f64) -> [f64; 2] {
    let (s, c) = angle.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn ortho_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let seed = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u_raw = cross3(n, seed);
    let u_len = dot3(u_raw, u_raw).sqrt().max(1e-12);
    let u = [u_raw[0] / u_len, u_raw[1] / u_len, u_raw[2] / u_len];
    let v = cross3(n, u);
    (u, v)
}

fn project_bbox(
    verts: &[[f64; 3]],
    origin: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
) -> (f64, f64, f64, f64) {
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &p in verts {
        let d = sub3(p, origin);
        let pu = dot3(d, u);
        let pv = dot3(d, v);
        u_min = u_min.min(pu);
        u_max = u_max.max(pu);
        v_min = v_min.min(pv);
        v_max = v_max.max(pv);
    }
    (u_min, u_max, v_min, v_max)
}
